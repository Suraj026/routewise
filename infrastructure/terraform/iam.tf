data "aws_caller_identity" "current" {}

locals {
  account         = data.aws_caller_identity.current.account_id
  model_ids       = compact(concat(local.models, [var.fallback_model_id]))
  model_arns      = [for id in local.model_ids : "arn:aws:bedrock:${local.region}::foundation-model/${id}"]
  parameter_names = var.langfuse == null ? [var.gateway_token_parameter] : [var.gateway_token_parameter, var.langfuse.secret_parameter]
  parameter_arns  = [for name in local.parameter_names : "arn:aws:ssm:${local.region}:${local.account}:parameter${name}"]
}

resource "aws_iam_role" "gateway" {
  name = "${var.name}-lambda"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "lambda.amazonaws.com" }
      Action    = "sts:AssumeRole"
    }]
  })
}

resource "aws_iam_role_policy" "gateway" {
  name = "${var.name}-runtime"
  role = aws_iam_role.gateway.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid    = "Converse"
        Effect = "Allow"
        Action = "bedrock:InvokeModel"
        Resource = concat(local.model_arns, [
          "arn:aws:bedrock:${local.region}:${local.account}:project/default"
        ])
      },
      {
        Sid      = "Cache"
        Effect   = "Allow"
        Action   = ["dynamodb:GetItem", "dynamodb:PutItem"]
        Resource = aws_dynamodb_table.cache.arn
      },
      {
        Sid      = "ReadSecrets"
        Effect   = "Allow"
        Action   = "ssm:GetParameter"
        Resource = local.parameter_arns
      },
      {
        Sid      = "WriteLogs"
        Effect   = "Allow"
        Action   = ["logs:CreateLogStream", "logs:PutLogEvents"]
        Resource = "${aws_cloudwatch_log_group.lambda.arn}:log-stream:*"
      }
    ]
  })
}
