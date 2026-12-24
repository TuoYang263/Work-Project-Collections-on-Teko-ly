terraform {
  required_version = "= 1.14.6"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.0"
    }
  }
  backend "s3" {
    bucket               = "nyc-v2-raw-438336772967-eu-central-1-an"
    key                  = "terraform-state/cloud-runtime/terraform.tfstate"
    workspace_key_prefix = "terraform-state/cloud-runtime/workspaces"
    region               = "eu-central-1"
    encrypt              = true
    use_lockfile         = true
  }
}
provider "aws" {
  region              = "eu-central-1"
  allowed_account_ids = ["438336772967"]
}
