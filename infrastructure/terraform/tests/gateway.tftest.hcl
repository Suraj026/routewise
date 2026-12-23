# No AWS credentials, remote state or live API calls.
mock_provider "aws" {
  override_during = plan

  mock_data "aws_caller_identity" {
    defaults = { account_id = "123456789012" }
  }
}

run "gateway" {
  command = plan

  assert {
    condition = (
      aws_lambda_function.gateway.handler == "app.main.handler" &&
      aws_lambda_function.gateway.runtime == "python3.12" &&
      aws_lambda_function.gateway.environment[0].variables["ROUTEWISE_MODE"] == "aws" &&
      aws_lambda_function.gateway.environment[0].variables["ROUTEWISE_POLICY_DIGEST"] == jsondecode(file("../../build/routewise.json")).ROUTEWISE_POLICY_DIGEST &&
      aws_lambda_function.gateway.timeout < aws_apigatewayv2_integration.gateway.timeout_milliseconds / 1000
    )
    error_message = "The Lambda handler must use the built policy inside the HTTP timeout."
  }

  assert {
    condition = (
      toset(keys(aws_apigatewayv2_route.gateway)) == toset(["GET /health", "GET /models", "POST /v1/chat/completions"]) &&
      length(aws_lambda_permission.api) == 3 &&
      one(aws_apigatewayv2_stage.demo.default_route_settings).throttling_rate_limit == 2 &&
      one(aws_apigatewayv2_stage.demo.default_route_settings).throttling_burst_limit == 4
    )
    error_message = "Expose only the three throttled routes."
  }

  assert {
    condition = (
      aws_dynamodb_table.cache.billing_mode == "PAY_PER_REQUEST" &&
      aws_dynamodb_table.cache.hash_key == "cache_key" &&
      aws_dynamodb_table.cache.ttl[0].enabled &&
      aws_dynamodb_table.cache.ttl[0].attribute_name == "expires_at" &&
      aws_cloudwatch_log_group.lambda.retention_in_days == 3 &&
      aws_cloudwatch_log_group.api.retention_in_days == 3 &&
      length(aws_cloudwatch_log_metric_filter.gateway) == 4
    )
    error_message = "The cache schema, log retention or reliability counters changed."
  }

  assert {
    condition = (
      length(local.model_arns) == 2 &&
      length(local.parameter_arns) == 1 &&
      !contains(keys(local.environment), "ROUTEWISE_GATEWAY_TOKEN") &&
      !contains(keys(local.environment), "ROUTEWISE_LANGFUSE_SECRET_KEY") &&
      local.environment["ROUTEWISE_FALLBACK_ENABLED"] == "false"
    )
    error_message = "Default access must use only the frozen model pair and a token parameter name."
  }
}

run "optional_services" {
  command = plan

  variables {
    fallback_model_id = "openai.gpt-oss-20b-1:0"
    langfuse = {
      base_url         = "https://us.cloud.langfuse.com"
      project_id       = "demo-project"
      secret_parameter = "/routewise/demo/langfuse"
    }
  }

  assert {
    condition = (
      length(local.model_arns) == 3 &&
      contains(local.parameter_arns, "arn:aws:ssm:us-west-2:123456789012:parameter/routewise/demo/langfuse") &&
      local.environment["ROUTEWISE_LANGFUSE_ENABLED"] == "true" &&
      local.environment["ROUTEWISE_LANGFUSE_SECRET_KEY_PARAMETER"] == "/routewise/demo/langfuse" &&
      jsondecode(local.environment["ROUTEWISE_FALLBACK_MODEL"]).model_id == var.fallback_model_id
    )
    error_message = "Optional services must grant access only to their configured resources."
  }
}

run "reject_wildcard_parameter" {
  command = plan

  variables {
    gateway_token_parameter = "/routewise/*"
  }

  expect_failures = [var.gateway_token_parameter]
}
