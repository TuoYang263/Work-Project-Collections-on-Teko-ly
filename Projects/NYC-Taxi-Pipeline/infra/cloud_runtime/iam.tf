# The existing Runtime and TerraformDeploy role trust policies are NOT
# managed here. An explicit, reviewed trust extension is a C4-C prerequisite.
resource "aws_iam_role" "source" {
  name                 = "NYCV2EC2SourceRole"
  permissions_boundary = "arn:aws:iam::${local.account}:policy/NYCV2EC2SourceBoundary"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "ec2.amazonaws.com" }
      Action    = "sts:AssumeRole"
    }]
  })
  tags = local.tags
}
resource "aws_iam_instance_profile" "source" {
  name = "NYCV2EC2SourceProfile"
  role = aws_iam_role.source.name
}
resource "aws_iam_role_policy_attachment" "ssm" {
  role       = aws_iam_role.source.name
  policy_arn = "arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore"
}
resource "aws_iam_role_policy" "source" {
  name = "nyc-v2-existing-role-chain-and-warehouse-state"
  role = aws_iam_role.source.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect = "Allow"
        Action = "sts:AssumeRole"
        Resource  = "arn:aws:iam::${local.account}:role/NYCV2RuntimeRole"
        Condition = { StringEquals = { "sts:RoleSessionName" = "nyc-v2-ec2-runtime" } }
      },
      {
        Effect    = "Allow"
        Action    = "sts:AssumeRole"
        Resource  = "arn:aws:iam::${local.account}:role/NYCV2TerraformDeployRole"
        Condition = { StringEquals = { "sts:RoleSessionName" = ["nyc-v2-ec2-deploy", "nyc-v2-ec2-terraform"] } }
      },
      {
        Effect   = "Allow"
        Action   = ["s3:GetBucketLocation"]
        Resource = "arn:aws:s3:::nyc-v2-raw-438336772967-eu-central-1-an"
      },
      {
        Effect    = "Allow"
        Action    = ["s3:ListBucket"]
        Resource  = "arn:aws:s3:::nyc-v2-raw-438336772967-eu-central-1-an"
        Condition = { StringLike = { "s3:prefix" = ["terraform-state/redshift-serverless/terraform.tfstate", "terraform-state/redshift-serverless/terraform.tfstate.tflock"] } }
      },
      {
        Effect   = "Allow"
        Action   = ["s3:GetObject", "s3:PutObject"]
        Resource = "arn:aws:s3:::nyc-v2-raw-438336772967-eu-central-1-an/terraform-state/redshift-serverless/terraform.tfstate"
      },
      {
        Effect   = "Allow"
        Action   = ["s3:GetObject", "s3:PutObject", "s3:DeleteObject"]
        Resource = "arn:aws:s3:::nyc-v2-raw-438336772967-eu-central-1-an/terraform-state/redshift-serverless/terraform.tfstate.tflock"
      }
    ]
  })
}
resource "aws_iam_role" "scheduler" {
  name                 = "NYCV2CloudWakeRole"
  permissions_boundary = "arn:aws:iam::${local.account}:policy/NYCV2CloudWakeBoundary"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "scheduler.amazonaws.com" }
      Action    = "sts:AssumeRole"
      Condition = {
        StringEquals = { "aws:SourceAccount" = local.account }
        ArnEquals    = { "aws:SourceArn" = "arn:aws:scheduler:eu-central-1:${local.account}:schedule-group/nyc-v2-cloud-runtime" }
      }
    }]
  })
  tags = local.tags
}
resource "aws_iam_role_policy" "scheduler" {
  role = aws_iam_role.scheduler.id
  name = "start-only-the-runtime-instance"
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect   = "Allow"
      Action   = "ec2:StartInstances"
      Resource = aws_instance.runtime.arn
    }]
  })
}
