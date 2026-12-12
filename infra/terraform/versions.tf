terraform {
  required_version = ">= 1.6"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.0"
    }
  }
}

provider "aws" {
  region  = var.region
  profile = var.aws_profile

  # Every resource gets these tags: easy to find, filter and attribute costs
  default_tags {
    tags = {
      Project   = "mobishift"
      ManagedBy = "terraform"
    }
  }
}
