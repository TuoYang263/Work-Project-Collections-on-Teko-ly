resource "aws_dynamodb_table" "execution_journal" {
  name         = "nyc-v2-execution-journal"
  billing_mode = "PAY_PER_REQUEST"
  hash_key     = "operation_id"

  attribute {
    name = "operation_id"
    type = "S"
  }

  deletion_protection_enabled = true

  lifecycle {
    prevent_destroy = true
  }

  tags = {
    Project     = "NYC-V2"
    Component   = "ExecutionJournal"
    ManagedBy   = "Terraform"
    Persistence = "Persistent"
  }
}