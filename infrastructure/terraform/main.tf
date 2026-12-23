provider "aws" {
  region = local.region

  default_tags {
    tags = { Project = "RouteWise", Environment = var.name }
  }
}

locals {
  root       = "${path.module}/../.."
  zip        = "${local.root}/build/routewise.zip"
  settings   = jsondecode(file("${local.root}/build/routewise.json"))
  policy     = jsondecode(file("${local.root}/results/validation/policy.json"))
  region     = local.policy.experiment.region
  models     = [for model in local.policy.models : model.model_id]
  prices     = jsondecode(file("${local.root}/config/pricing.oregon.json"))
  priced_ids = [for p in local.prices : p.model.model_id if p.region == local.region && p.service_tier == "standard" && p.model.provider == "bedrock"]

  environment = merge({
    ROUTEWISE_MODE                    = "aws"
    ROUTEWISE_LIVE_ENABLED            = "true"
    ROUTEWISE_AWS_REGION              = local.region
    ROUTEWISE_ROUTER_PATH             = local.settings.ROUTEWISE_ROUTER_PATH
    ROUTEWISE_POLICY_DIR              = local.settings.ROUTEWISE_POLICY_DIR
    ROUTEWISE_POLICY_DIGEST           = local.settings.ROUTEWISE_POLICY_DIGEST
    ROUTEWISE_PRICING_FILE            = local.settings.ROUTEWISE_PRICING_FILE
    ROUTEWISE_SMALL_MODEL             = jsonencode(local.policy.models[0])
    ROUTEWISE_STRONG_MODEL            = jsonencode(local.policy.models[1])
    ROUTEWISE_GATEWAY_TOKEN_PARAMETER = var.gateway_token_parameter
    ROUTEWISE_CACHE_TABLE             = aws_dynamodb_table.cache.name
    ROUTEWISE_PRIMARY_TIMEOUT_S       = tostring(var.timeouts.primary)
    ROUTEWISE_FALLBACK_TIMEOUT_S      = tostring(var.timeouts.fallback)
    ROUTEWISE_REQUEST_TIMEOUT_S       = tostring(var.timeouts.request)
    ROUTEWISE_FALLBACK_ENABLED        = tostring(var.fallback_model_id != null)
    ROUTEWISE_LANGFUSE_ENABLED        = tostring(var.langfuse != null)
    }, var.fallback_model_id == null ? {} : {
    ROUTEWISE_FALLBACK_MODEL = jsonencode({ provider = "bedrock", model_id = var.fallback_model_id })
    }, var.langfuse == null ? {} : {
    ROUTEWISE_LANGFUSE_BASE_URL             = var.langfuse.base_url
    ROUTEWISE_LANGFUSE_PROJECT_ID           = var.langfuse.project_id
    ROUTEWISE_LANGFUSE_SECRET_KEY_PARAMETER = var.langfuse.secret_parameter
    ROUTEWISE_LANGFUSE_TIMEOUT_S            = "5"
  })
}

resource "aws_dynamodb_table" "cache" {
  name         = "${var.name}-cache"
  billing_mode = "PAY_PER_REQUEST"
  hash_key     = "cache_key"

  attribute {
    name = "cache_key"
    type = "S"
  }

  ttl {
    attribute_name = "expires_at"
    enabled        = true
  }
}

resource "aws_lambda_function" "gateway" {
  function_name    = var.name
  role             = aws_iam_role.gateway.arn
  handler          = "app.main.handler"
  runtime          = "python3.12"
  architectures    = ["x86_64"]
  filename         = local.zip
  source_code_hash = filebase64sha256(local.zip)
  timeout          = var.timeouts.lambda
  memory_size      = 512

  environment {
    variables = local.environment
  }

  lifecycle {
    precondition {
      condition     = local.settings.ROUTEWISE_AWS_REGION == local.region && local.region == "us-west-2"
      error_message = "Rebuild the package for the approved Oregon study."
    }
    precondition {
      condition     = var.fallback_model_id == null ? true : contains(local.priced_ids, var.fallback_model_id) && !contains(local.models, var.fallback_model_id)
      error_message = "The backup must be a distinct Bedrock model in the Oregon price snapshot."
    }
  }

  depends_on = [aws_iam_role_policy.gateway]
}

resource "aws_apigatewayv2_api" "gateway" {
  name          = var.name
  protocol_type = "HTTP"
}

resource "aws_apigatewayv2_integration" "gateway" {
  api_id                 = aws_apigatewayv2_api.gateway.id
  integration_type       = "AWS_PROXY"
  integration_method     = "POST"
  integration_uri        = aws_lambda_function.gateway.invoke_arn
  payload_format_version = "2.0"
  timeout_milliseconds   = 30000
}

# FastAPI verifies the bearer token on every request, including health checks.
resource "aws_apigatewayv2_route" "gateway" {
  for_each  = toset(["GET /health", "GET /models", "POST /v1/chat/completions"])
  api_id    = aws_apigatewayv2_api.gateway.id
  route_key = each.key
  target    = "integrations/${aws_apigatewayv2_integration.gateway.id}"
}

resource "aws_lambda_permission" "api" {
  for_each      = aws_apigatewayv2_route.gateway
  action        = "lambda:InvokeFunction"
  function_name = aws_lambda_function.gateway.function_name
  principal     = "apigateway.amazonaws.com"
  source_arn    = "${aws_apigatewayv2_api.gateway.execution_arn}/$default/${replace(each.key, " ", "")}"
}

resource "aws_apigatewayv2_stage" "demo" {
  api_id      = aws_apigatewayv2_api.gateway.id
  name        = "$default"
  auto_deploy = true

  default_route_settings {
    throttling_rate_limit  = var.throttle.rate
    throttling_burst_limit = var.throttle.burst
  }

  access_log_settings {
    destination_arn = aws_cloudwatch_log_group.api.arn
    format = jsonencode({
      request_id  = "$context.requestId"
      route       = "$context.routeKey"
      status      = "$context.status"
      duration_ms = "$context.responseLatency"
    })
  }

  depends_on = [aws_lambda_permission.api]
}
