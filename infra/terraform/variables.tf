variable "region" {
  description = "AWS region (this account's organization SCP allows ap-southeast-2)"
  type        = string
  default     = "ap-southeast-2"
}

variable "aws_profile" {
  description = "AWS CLI profile with credentials"
  type        = string
  default     = "mobishift"
}

variable "instance_type" {
  description = "EC2 instance size (the ML image needs about 1 GB of RAM)"
  type        = string
  default     = "t3.small"
}

variable "public_key_path" {
  description = "SSH public key installed for the ubuntu user"
  type        = string
  default     = "~/.ssh/mobishift-key.pub"
}

variable "ssh_cidr" {
  description = "Who may reach SSH: 0.0.0.0/0 because GitHub-hosted runners deploy over SSH"
  type        = string
  default     = "0.0.0.0/0"
}
