locals {
  heartbeat_bucket = "nyc-v2-raw-438336772967-eu-central-1-an"
  heartbeat_key    = "cloud-runtime/health/heartbeat.json"
  watchdog         = var.watchdog_zip != null
  watchdog_name    = "nyc-v2-runtime-watchdog"
  wake_minute      = 60 * tonumber(split(" ", trimprefix(var.wake_schedule_utc, "cron("))[1]) + tonumber(split(" ", trimprefix(var.wake_schedule_utc, "cron("))[0])
}
variable "watchdog_zip" {
  type        = string
  default     = null
  description = "Path to reviewed, deterministic watchdog zip. Null omits watcher resources; never enable wake without an accepted watcher."
}
variable "watchdog_max_runtime_minutes" {
  type    = number
  default = 180
  validation {
    condition     = var.watchdog_max_runtime_minutes >= 30 && var.watchdog_max_runtime_minutes <= 720 && floor(var.watchdog_max_runtime_minutes) == var.watchdog_max_runtime_minutes
    error_message = "Supply reviewed bounded runtime minutes."
  }
}
variable "watchdog_manifest_sha256" {
  type    = string
  default = null
  validation {
    condition     = var.watchdog_manifest_sha256 == null ? true : can(regex("^[0-9a-f]{64}$", var.watchdog_manifest_sha256))
    error_message = "Exact approved runtime release manifest SHA256 required."
  }
}
variable "watchdog_alert_email" {
  type      = string
  default   = null
  sensitive = true
}
resource "aws_iam_role_policy" "heartbeat" {
  role = aws_iam_role.source.id
  name = "write-only-exact-runtime-heartbeat"
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect   = "Allow"
      Action   = "s3:PutObject"
      Resource = "arn:aws:s3:::${local.heartbeat_bucket}/${local.heartbeat_key}"
      Condition = { StringEquals = { "s3:x-amz-server-side-encryption" = "AES256" } }
    }]
  })
}
resource "aws_iam_role" "watchdog" {
  count                = local.watchdog ? 1 : 0
  name                 = local.watchdog_name
  permissions_boundary = "arn:aws:iam::${local.account}:policy/NYCV2CloudWatchdogBoundary"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{ Effect = "Allow", Action = "sts:AssumeRole", Principal = { Service = "lambda.amazonaws.com" } }]
  })
}
resource "aws_cloudwatch_log_group" "watchdog" {
  count             = local.watchdog ? 1 : 0
  name              = "/aws/lambda/${local.watchdog_name}"
  retention_in_days = 7
}
resource "aws_iam_role_policy" "watchdog" {
  count = local.watchdog ? 1 : 0
  name  = "observe-runtime-only"
  role  = aws_iam_role.watchdog[0].id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      { Effect = "Allow", Action = "ec2:DescribeInstances", Resource = "*", Condition = { StringEquals = { "aws:RequestedRegion" = "eu-central-1" } } },
      { Effect = "Allow", Action = "s3:GetObject", Resource = "arn:aws:s3:::${local.heartbeat_bucket}/${local.heartbeat_key}" },
      { Effect = "Allow", Action = "cloudwatch:PutMetricData", Resource = "*", Condition = { StringEquals = { "cloudwatch:namespace" = "NYCV2/CloudRuntime" } } },
      { Effect = "Allow", Action = ["logs:CreateLogStream", "logs:PutLogEvents"], Resource = "${aws_cloudwatch_log_group.watchdog[0].arn}:*" }
    ]
  })
}
resource "aws_lambda_function" "watchdog" {
  count                          = local.watchdog ? 1 : 0
  function_name                  = local.watchdog_name
  role                           = aws_iam_role.watchdog[0].arn
  filename                       = var.watchdog_zip
  source_code_hash               = var.watchdog_zip == null ? null : filebase64sha256(var.watchdog_zip)
  runtime                        = "python3.12"
  handler                        = "watchdog.handler"
  timeout                        = 60
  memory_size                    = 128
  reserved_concurrent_executions = 1
  environment {
    variables = {
      INSTANCE_ID     = aws_instance.runtime.id
      ACCOUNT         = local.account
      BUCKET          = local.heartbeat_bucket
      KEY             = local.heartbeat_key
      WAKE_MINUTE     = tostring(local.wake_minute)
      MAX_MINUTES     = tostring(var.watchdog_max_runtime_minutes)
      MANIFEST_SHA256 = var.watchdog_manifest_sha256
    }
  }
  lifecycle {
    precondition {
      condition     = local.wake_minute < 360 && local.wake_minute >= 0 && var.watchdog_max_runtime_minutes >= 365 - local.wake_minute
      error_message = "Watchdog must share the approved pre-06:00 UTC wake and bounded deadline."
    }
    precondition {
      condition     = var.watchdog_alert_email != null && var.watchdog_manifest_sha256 != null
      error_message = "Watchdog requires an approved manifest digest and email recipient before provisioning."
    }
  }
  depends_on = [aws_iam_role_policy.watchdog]
}
resource "aws_lambda_function_event_invoke_config" "watchdog" {
  count                        = local.watchdog ? 1 : 0
  function_name                = aws_lambda_function.watchdog[0].function_name
  maximum_event_age_in_seconds = 120
  maximum_retry_attempts       = 0
}
resource "aws_cloudwatch_event_rule" "watchdog" {
  count               = local.watchdog ? 1 : 0
  name                = local.watchdog_name
  schedule_expression = "rate(5 minutes)"
  state               = "DISABLED"
}
resource "aws_cloudwatch_event_target" "watchdog" {
  count = local.watchdog ? 1 : 0
  rule  = aws_cloudwatch_event_rule.watchdog[0].name
  arn   = aws_lambda_function.watchdog[0].arn
  retry_policy {
    maximum_event_age_in_seconds = 180
    maximum_retry_attempts       = 1
  }
}
resource "aws_lambda_permission" "watchdog" {
  count          = local.watchdog ? 1 : 0
  statement_id   = "ExactInfrastructureWatchdogSchedule"
  action         = "lambda:InvokeFunction"
  function_name  = aws_lambda_function.watchdog[0].function_name
  principal      = "events.amazonaws.com"
  source_arn     = aws_cloudwatch_event_rule.watchdog[0].arn
  source_account = local.account
}
resource "aws_sns_topic" "watchdog" {
  count = local.watchdog ? 1 : 0
  name  = local.watchdog_name
}
resource "aws_sns_topic_subscription" "watchdog" {
  count     = local.watchdog ? 1 : 0
  topic_arn = aws_sns_topic.watchdog[0].arn
  protocol  = "email"
  endpoint  = var.watchdog_alert_email
}
resource "aws_cloudwatch_metric_alarm" "watchdog" {
  count               = local.watchdog ? 1 : 0
  alarm_name          = local.watchdog_name
  namespace           = "NYCV2/CloudRuntime"
  metric_name         = "WatchdogFault"
  dimensions          = { InstanceId = aws_instance.runtime.id }
  period              = 300
  evaluation_periods  = 2
  datapoints_to_alarm = 2
  statistic           = "Maximum"
  threshold           = 1
  comparison_operator = "GreaterThanOrEqualToThreshold"
  treat_missing_data  = "breaching"
  actions_enabled     = false
  alarm_actions       = [aws_sns_topic.watchdog[0].arn]
}

resource "aws_sns_topic_policy" "watchdog" {
  count = local.watchdog ? 1 : 0
  arn   = aws_sns_topic.watchdog[0].arn
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "cloudwatch.amazonaws.com" }
      Action    = "sns:Publish"
      Resource  = aws_sns_topic.watchdog[0].arn
      Condition = {
        StringEquals = { "aws:SourceAccount" = local.account }
        ArnEquals    = { "aws:SourceArn" = "arn:aws:cloudwatch:eu-central-1:${local.account}:alarm:${local.watchdog_name}" }
      }
    }]
  })
}
