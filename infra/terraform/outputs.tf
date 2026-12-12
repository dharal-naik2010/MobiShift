output "public_ip" {
  description = "Elastic IP of the MobiShift server"
  value       = aws_eip.app.public_ip
}

output "url" {
  value = "http://${aws_eip.app.public_ip}"
}

output "ssh_command" {
  value = "ssh -i ~/.ssh/mobishift-key.pem ubuntu@${aws_eip.app.public_ip}"
}

output "ami_name" {
  value = data.aws_ami.ubuntu.name
}
