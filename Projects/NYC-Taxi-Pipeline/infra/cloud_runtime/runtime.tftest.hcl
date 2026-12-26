# Mock-only plan; no AWS requests.
mock_provider "aws" {
  mock_data "aws_subnet" {
    defaults = {
      vpc_id            = "vpc-0c9ec662214c94fca"
      availability_zone = "eu-central-1a"
    }
  }
  mock_data "aws_ami" {
    defaults = {
      architecture = "x86_64"
    }
  }
}
variables {
  ami_id            = "ami-0123456789abcdef0"
  public_subnet_id  = "subnet-0123456789abcdef0"
  serving_ipv4_cidr = "192.0.2.10/32"
  wake_schedule_utc = "cron(50 5 * * ? *)"
}
run "offline_candidate" {
  command = plan
  assert {
    condition = aws_iam_role.source.permissions_boundary == "arn:aws:iam::438336772967:policy/NYCV2EC2SourceBoundary" && aws_iam_role.scheduler.permissions_boundary == "arn:aws:iam::438336772967:policy/NYCV2CloudWakeBoundary"
    error_message = "Missing workload permissions boundary"
  }
  assert {
    condition     = aws_scheduler_schedule.wake.state == "DISABLED"
    error_message = "Initial wake must be disabled"
  }
  assert {
    condition     = aws_instance.runtime.instance_type == "m7a.xlarge" && aws_instance.runtime.disable_api_termination
    error_message = "Unexpected compute or deletion boundary"
  }
  assert {
    condition     = !aws_instance.runtime.associate_public_ip_address
    error_message = "Runtime must not receive an additional ephemeral public IPv4."
  }
  assert {
    condition     = aws_eip.runtime.domain == "vpc" && aws_eip.runtime.network_border_group == "eu-central-1" && aws_eip.runtime.tags.Project == "nyc-v2-cloud-runtime" && aws_eip.runtime.tags.Lifecycle == "persistent-runtime" && aws_eip.runtime.tags.Name == "nyc-v2-runtime-eip"
    error_message = "Fixed IPv4 must be the one tagged regional runtime address."
  }
  assert {
    condition     = !aws_eip_association.runtime.allow_reassociation
    error_message = "Do not request EIP reassociation."
  }
  assert {
    condition     = aws_vpc_security_group_egress_rule.vps.cidr_ipv4 == var.serving_ipv4_cidr && aws_vpc_security_group_egress_rule.vps.from_port == var.delivery_port && aws_vpc_security_group_egress_rule.vps.to_port == var.delivery_port
    error_message = "SSH egress must remain restricted to the reviewed VPS /32 and port."
  }
  assert {
    condition     = aws_instance.runtime.metadata_options[0].http_tokens == "required" && aws_instance.runtime.metadata_options[0].http_protocol_ipv6 == "disabled"
    error_message = "IMDSv2 only"
  }
  assert {
    condition     = aws_ebs_volume.data.encrypted && aws_ebs_volume.data.size == 15
    error_message = "Expected encrypted durable volume"
  }
  assert {
    condition     = aws_security_group.runtime.tags.Project != "nyc-v2"
    error_message = "Persistent runtime must not match warehouse inventory tags"
  }
}

# The local verifier builds this exact ZIP before running the mock plan.
run "offline_watchdog_candidate" {
  command = plan
  assert {
    condition = aws_iam_role.watchdog[0].permissions_boundary == "arn:aws:iam::438336772967:policy/NYCV2CloudWatchdogBoundary"
    error_message = "Missing watchdog permissions boundary"
  }
  variables {
    watchdog_zip                 = "watchdog.zip"
    watchdog_alert_email         = "owner@example.invalid"
    watchdog_manifest_sha256     = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    watchdog_max_runtime_minutes = 60
  }
  assert {
    condition     = aws_cloudwatch_event_rule.watchdog[0].state == "DISABLED" && !aws_cloudwatch_metric_alarm.watchdog[0].actions_enabled
    error_message = "Independent watchdog schedule and notifications must be disabled initially."
  }
  assert {
    condition     = aws_lambda_function.watchdog[0].reserved_concurrent_executions == 1 && aws_lambda_function_event_invoke_config.watchdog[0].maximum_retry_attempts == 0
    error_message = "Unexpected watcher concurrency or retry boundary."
  }
  assert {
    condition     = aws_cloudwatch_metric_alarm.watchdog[0].treat_missing_data == "breaching"
    error_message = "Unavailable watchdog must not appear healthy."
  }
}
