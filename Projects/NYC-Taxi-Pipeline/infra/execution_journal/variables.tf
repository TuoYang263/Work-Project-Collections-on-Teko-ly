variable "aws_region" {
  description = "AWS Region for NYC V2 Execution Journal."
  type        = string
  default     = "eu-central-1"
  nullable    = false

  validation {
    condition     = var.aws_region == "eu-central-1"
    error_message = "NYC V2 only supports eu-central-1."
  }
}