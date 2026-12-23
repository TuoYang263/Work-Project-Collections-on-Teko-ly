variable "ami_id" {
  type        = string
  description = "Explicit reviewed x86_64 Linux AMI ID; no automatic latest lookup."
  validation {
    condition     = can(regex("^ami-[0-9a-f]{8,17}$", var.ami_id))
    error_message = "Supply the exact approved AMI."
  }
}
variable "public_subnet_id" {
  type        = string
  description = "Reviewed public subnet in the existing Frankfurt VPC."
}
variable "serving_ipv4_cidr" {
  type        = string
  description = "Exact approved VPS IPv4 /32."
  validation {
    condition     = can(cidrhost(var.serving_ipv4_cidr, 0)) && can(regex("^[0-9.]+/32$", var.serving_ipv4_cidr))
    error_message = "An exact IPv4 /32 is required."
  }
}
variable "delivery_port" {
  type    = number
  default = 22
  validation {
    condition     = var.delivery_port >= 1 && var.delivery_port <= 65535 && floor(var.delivery_port) == var.delivery_port
    error_message = "Supply the reviewed delivery port."
  }
}
variable "wake_schedule_utc" {
  type        = string
  description = "Candidate daily UTC cron selected after boot lead is measured. Always disabled in this increment."
  validation {
    condition     = can(regex("^cron\\([0-9]{1,2} [0-9]{1,2} \\* \\* \\? \\*\\)$", var.wake_schedule_utc))
    error_message = "Supply a daily UTC schedule expression."
  }
}
