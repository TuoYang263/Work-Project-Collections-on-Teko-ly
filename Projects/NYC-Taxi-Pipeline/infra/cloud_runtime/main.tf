# C4-B offline candidate; terraform apply starts a billable EC2 instance.
# The separate project tag is intentional: temporary warehouse inventory
# treats Project=nyc-v2 as owned by the Redshift stack.
locals {
  account = "438336772967"
  vpc     = "vpc-0c9ec662214c94fca"
  tags    = { Project = "nyc-v2-cloud-runtime", Lifecycle = "persistent-runtime" }
}
data "aws_subnet" "selected" {
  id = var.public_subnet_id
}
data "aws_ami" "selected" {
  filter {
    name   = "image-id"
    values = [var.ami_id]
  }
}
resource "aws_security_group" "runtime" {
  name_prefix = "nyc-v2-runtime-"
  description = "No inbound; HTTPS egress and exact VPS delivery"
  vpc_id      = local.vpc
  tags        = local.tags
}
resource "aws_vpc_security_group_egress_rule" "https" {
  security_group_id = aws_security_group.runtime.id
  cidr_ipv4         = "0.0.0.0/0"
  ip_protocol       = "tcp"
  from_port         = 443
  to_port           = 443
}
resource "aws_vpc_security_group_egress_rule" "vps" {
  security_group_id = aws_security_group.runtime.id
  cidr_ipv4         = var.serving_ipv4_cidr
  ip_protocol       = "tcp"
  from_port         = var.delivery_port
  to_port           = var.delivery_port
}
resource "aws_instance" "runtime" {
  ami                                  = var.ami_id
  instance_type                        = "m7a.xlarge"
  subnet_id                            = var.public_subnet_id
  vpc_security_group_ids               = [aws_security_group.runtime.id]
  associate_public_ip_address          = false
  iam_instance_profile                 = aws_iam_instance_profile.source.name
  disable_api_termination              = true
  instance_initiated_shutdown_behavior = "stop"
  monitoring                           = false

  metadata_options {
    http_endpoint               = "enabled"
    http_tokens                 = "required"
    http_put_response_hop_limit = 2
    http_protocol_ipv6          = "disabled"
    instance_metadata_tags      = "disabled"
  }
  root_block_device {
    encrypted             = true
    volume_type           = "gp3"
    volume_size           = 25
    delete_on_termination = true
  }
  tags = merge(local.tags, { Name = "nyc-v2-runtime" })
  lifecycle {
    prevent_destroy = true

    # Provider reads an attached EIP as a public-IP association.
    # Preserve false on creation; reconcile this field after creation.
    ignore_changes = [associate_public_ip_address]

    precondition {
      condition     = data.aws_subnet.selected.vpc_id == local.vpc && data.aws_ami.selected.architecture == "x86_64"
      error_message = "Runtime must use reviewed Frankfurt VPC and x86_64 AMI."
    }
  }
}
# Stable egress identity for the existing restricted VPS SSH allowlist.
# No inbound security-group rules or runtime address-management permissions.
resource "aws_eip" "runtime" {
  domain               = "vpc"
  network_border_group = "eu-central-1"
  tags                 = merge(local.tags, { Name = "nyc-v2-runtime-eip" })
  lifecycle {
    prevent_destroy = true
  }
}
resource "aws_eip_association" "runtime" {
  allocation_id       = aws_eip.runtime.id
  instance_id         = aws_instance.runtime.id
  allow_reassociation = false
  lifecycle {
    prevent_destroy = true
  }
}
resource "aws_ebs_volume" "data" {
  availability_zone = data.aws_subnet.selected.availability_zone
  encrypted         = true
  type              = "gp3"
  size              = 15
  tags              = merge(local.tags, { Name = "nyc-v2-runtime-data" })
  lifecycle {
    prevent_destroy = true
  }
}
resource "aws_volume_attachment" "data" {
  device_name  = "/dev/sdf"
  volume_id    = aws_ebs_volume.data.id
  instance_id  = aws_instance.runtime.id
  force_detach = false
  lifecycle {
    prevent_destroy = true
  }
}
resource "aws_scheduler_schedule_group" "runtime" {
  name = "nyc-v2-cloud-runtime"
  tags = local.tags
}
resource "aws_scheduler_schedule" "wake" {
  name                         = "nyc-v2-runtime-wake"
  group_name                   = aws_scheduler_schedule_group.runtime.name
  schedule_expression          = var.wake_schedule_utc
  schedule_expression_timezone = "UTC"
  state                        = "DISABLED"
  flexible_time_window {
    mode = "OFF"
  }
  target {
    arn      = "arn:aws:scheduler:::aws-sdk:ec2:startInstances"
    role_arn = aws_iam_role.scheduler.arn
    input    = jsonencode({ InstanceIds = [aws_instance.runtime.id] })
    retry_policy {
      maximum_event_age_in_seconds = 300
      maximum_retry_attempts       = 1
    }
  }
}
output "runtime_identity" {
  value = {
    instance_id    = aws_instance.runtime.id
    data_volume_id = aws_ebs_volume.data.id
    source_role    = aws_iam_role.source.name
  }
}
# Separate operator-facing network identity; existing runtime_identity contract stays unchanged.
output "runtime_delivery_network" {
  value = {
    public_ipv4    = aws_eip.runtime.public_ip
    allocation_id  = aws_eip.runtime.id
    association_id = aws_eip_association.runtime.id
  }
}
