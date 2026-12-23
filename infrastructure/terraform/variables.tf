variable "name" {
  type        = string
  default     = "routewise-demo"
  description = "Unique prefix for temporary resources in this account."

  validation {
    condition     = can(regex("^[a-z][a-z0-9-]{2,39}$", var.name))
    error_message = "Use 3 to 40 lowercase letters, digits or hyphens, starting with a letter."
  }
}

variable "gateway_token_parameter" {
  type        = string
  default     = "/routewise/demo/gateway-token"
  description = "Name of an existing SSM SecureString containing the gateway token."

  validation {
    condition     = can(regex("^(/[a-zA-Z0-9_.-]+)+$", var.gateway_token_parameter))
    error_message = "Supply a parameter path without wildcards, never a token."
  }
}

variable "langfuse" {
  type = object({
    base_url         = string
    project_id       = string
    secret_parameter = string
  })
  default     = null
  description = "Optional Langfuse Cloud origin, project ID and SSM SecureString name."

  validation {
    condition = var.langfuse == null ? true : (
      contains(["https://cloud.langfuse.com", "https://us.cloud.langfuse.com", "https://jp.cloud.langfuse.com", "https://hipaa.cloud.langfuse.com"], var.langfuse.base_url) &&
      can(regex("^[a-zA-Z0-9_-]+$", var.langfuse.project_id)) &&
      can(regex("^(/[a-zA-Z0-9_.-]+)+$", var.langfuse.secret_parameter)) &&
      var.langfuse.secret_parameter != var.gateway_token_parameter
    )
    error_message = "Use a Langfuse Cloud origin, a project ID and a separate secret parameter path."
  }
}

variable "fallback_model_id" {
  type        = string
  default     = null
  description = "Optional distinct Bedrock backup with a price in the packaged Oregon catalog."

  validation {
    condition     = var.fallback_model_id == null ? true : can(regex("^[a-zA-Z0-9.:-]+$", var.fallback_model_id))
    error_message = "Use a single regional foundation model ID."
  }
}

variable "throttle" {
  type = object({
    rate  = number
    burst = number
  })
  default     = { rate = 2, burst = 4 }
  description = "HTTP API requests per second and burst capacity."

  validation {
    condition     = var.throttle.rate > 0 && var.throttle.burst >= 1 && floor(var.throttle.burst) == var.throttle.burst
    error_message = "Use a positive rate and a positive whole burst capacity."
  }
}

variable "timeouts" {
  type = object({
    primary  = number
    fallback = number
    request  = number
    lambda   = number
  })
  default     = { primary = 14, fallback = 8, request = 24, lambda = 28 }
  description = "Timeouts in seconds. API Gateway allows 30 seconds for the integration."

  validation {
    condition = (
      var.timeouts.primary > 0 && var.timeouts.fallback > 0 &&
      var.timeouts.primary + var.timeouts.fallback < var.timeouts.request &&
      var.timeouts.request < var.timeouts.lambda && var.timeouts.lambda < 30 &&
      floor(var.timeouts.lambda) == var.timeouts.lambda
    )
    error_message = "Keep primary plus fallback below the request budget, then allow time for Lambda and HTTP responses."
  }
}
