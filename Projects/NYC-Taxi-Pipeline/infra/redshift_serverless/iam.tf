data "aws_caller_identity" "current" {}

# Trust policy for the dedicated Redshift COPY role.
data "aws_iam_policy_document" "redshift_copy_trust" {

  statement {
    sid     = "AllowRedshiftAssumeRole"
    effect  = "Allow"
    actions = ["sts:AssumeRole"]

    principals {
      type = "Service"

      identifiers = [
        "redshift-serverless.amazonaws.com",
        "redshift.amazonaws.com"
      ]
    }

    condition {
      test     = "StringEquals"
      variable = "aws:SourceAccount"
      values   = [data.aws_caller_identity.current.account_id]
    }

    condition {
      test     = "ArnLike"
      variable = "aws:SourceArn"

      values = [
        "arn:aws:redshift-serverless:${var.aws_region}:${data.aws_caller_identity.current.account_id}:workgroup/*"
      ]
    }
  }

  # Enable the verified database-user trust path only after
  # an actual workgroup identity has been explicitly approved.

  dynamic "statement" {

    for_each = (
      var.approved_copy_workgroup_id == null
      ? []
      : [var.approved_copy_workgroup_id]
    )

    content {
      sid     = "AllowApprovedServerlessDatabaseUser"
      effect  = "Allow"
      actions = ["sts:AssumeRole"]

      principals {
        type = "Service"

        identifiers = [
          "redshift-serverless.amazonaws.com",
          "redshift.amazonaws.com"
        ]
      }

      condition {
        test     = "StringEquals"
        variable = "sts:ExternalId"

        values = [
          format(
            "arn:aws:redshift:%s:%s:dbuser:serverless-%s-%s/IAMR:NYCV2RuntimeRole",
            var.aws_region,
            data.aws_caller_identity.current.account_id,
            data.aws_caller_identity.current.account_id,
            statement.value
          )
        ]
      }
    }
  }
}

# Dedicated COPY role with an existing permissions boundary.
resource "aws_iam_role" "redshift_copy" {

  name        = "nyc-v2-redshift-copy"
  description = "Read verified NYC V2 serving releases"

  assume_role_policy = data.aws_iam_policy_document.redshift_copy_trust.json

  permissions_boundary = "arn:aws:iam::${data.aws_caller_identity.current.account_id}:policy/NYCV2RedshiftCopyBoundary"

  tags = {
    Name      = "nyc-v2-redshift-copy"
    Project   = "nyc-v2"
    ManagedBy = "Terraform"
  }
}

# Least-privilege S3 permissions for Redshift COPY.
data "aws_iam_policy_document" "redshift_copy_s3" {

  statement {
    sid     = "ReadVerifiedServingRelease"
    effect  = "Allow"
    actions = ["s3:GetObject"]

    resources = [
      for release_id in local.serving_release_ids :
      "arn:aws:s3:::${var.serving_bucket_name}/serving/releases/${release_id}/*"
    ]
  }

  statement {
    sid     = "ListServingBucket"
    effect  = "Allow"
    actions = ["s3:ListBucket"]

    resources = [
      "arn:aws:s3:::${var.serving_bucket_name}"
    ]
  }
}

resource "aws_iam_role_policy" "redshift_copy_s3" {

  name   = "nyc-v2-redshift-copy-s3"
  role   = aws_iam_role.redshift_copy.id
  policy = data.aws_iam_policy_document.redshift_copy_s3.json
}
