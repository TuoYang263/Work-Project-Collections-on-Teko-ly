output "serving_deployment" {
  description = "Redshift serving deployment identity."

  value = {
    workgroup_name = aws_redshiftserverless_workgroup.serving.workgroup_name
    workgroup_arn  = aws_redshiftserverless_workgroup.serving.arn
    namespace_arn  = aws_redshiftserverless_namespace.serving.arn
    copy_role_arn  = aws_iam_role.redshift_copy.arn
    database       = aws_redshiftserverless_namespace.serving.db_name
    bucket         = var.serving_bucket_name
    release_id     = var.serving_release_id
  }
}