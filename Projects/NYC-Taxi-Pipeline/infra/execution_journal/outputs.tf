output "journal_table_name" {
  description = "Execution journal DynamoDB table name."
  value       = aws_dynamodb_table.execution_journal.name
}

output "journal_table_arn" {
  description = "Execution journal DynamoDB table ARN."
  value       = aws_dynamodb_table.execution_journal.arn
}