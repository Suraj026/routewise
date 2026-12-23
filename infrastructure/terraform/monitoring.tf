resource "aws_cloudwatch_log_group" "lambda" {
  name              = "/aws/lambda/${var.name}"
  retention_in_days = 3
}

resource "aws_cloudwatch_log_group" "api" {
  name              = "/aws/vendedlogs/apis/${var.name}"
  retention_in_days = 3
}

locals {
  namespace = "RouteWise/${var.name}"
  # Match the gateway's allowlisted JSON events. Lambda errors exclude handled HTTP errors.
  counters = {
    ApplicationErrors  = "{ $.event = \"completion\" && $.status_code >= 400 }"
    ProviderFailures   = "{ $.event = \"attempt\" && $.failure = * }"
    FallbackAttempts   = "{ $.event = \"attempt\" && $.attempt = \"fallback\" }"
    FallbackRecoveries = "{ $.event = \"completion\" && $.fallback_used IS TRUE && $.status_code = 200 }"
  }
  api_id = aws_apigatewayv2_api.gateway.id
  panels = [
    {
      title = "HTTP requests and errors"
      stat  = "Sum"
      metrics = [for name in ["Count", "4xx", "5xx"] :
        ["AWS/ApiGateway", name, "ApiId", local.api_id]
      ]
    },
    {
      title = "Lambda invocations and errors"
      stat  = "Sum"
      metrics = [for name in ["Invocations", "Errors", "Throttles"] :
        ["AWS/Lambda", name, "FunctionName", var.name]
      ]
    },
    {
      title = "P95 latency and duration (ms)"
      stat  = "p95"
      metrics = [
        ["AWS/ApiGateway", "Latency", "ApiId", local.api_id],
        ["AWS/Lambda", "Duration", "FunctionName", var.name]
      ]
    },
    {
      title   = "Application errors, provider failures and fallback"
      stat    = "Sum"
      metrics = [for name in keys(local.counters) : [local.namespace, name]]
    }
  ]
}

resource "aws_cloudwatch_log_metric_filter" "gateway" {
  for_each       = local.counters
  log_group_name = aws_cloudwatch_log_group.lambda.name
  name           = each.key
  pattern        = each.value

  metric_transformation {
    name          = each.key
    namespace     = local.namespace
    value         = "1"
    default_value = 0
  }
}

resource "aws_cloudwatch_dashboard" "gateway" {
  dashboard_name = var.name
  dashboard_body = jsonencode({
    widgets = [for i, panel in local.panels : {
      type   = "metric"
      x      = (i % 2) * 12
      y      = floor(i / 2) * 6
      width  = 12
      height = 6
      properties = merge(panel, {
        view   = "timeSeries"
        region = local.region
        period = 60
      })
    }]
  })
}
