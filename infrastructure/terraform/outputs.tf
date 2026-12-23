output "gateway_url" {
  description = "HTTPS base URL of the authenticated gateway."
  value       = aws_apigatewayv2_api.gateway.api_endpoint
}

output "dashboard_url" {
  description = "CloudWatch dashboard for this demo."
  value       = "https://${local.region}.console.aws.amazon.com/cloudwatch/home?region=${local.region}#dashboards:name=${aws_cloudwatch_dashboard.gateway.dashboard_name}"
}

output "lambda_log_group" {
  value = aws_cloudwatch_log_group.lambda.name
}

output "api_log_group" {
  value = aws_cloudwatch_log_group.api.name
}

output "cache_table" {
  value = aws_dynamodb_table.cache.name
}
