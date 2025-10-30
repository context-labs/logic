#!/usr/bin/env python3
"""
CLI tool for generating verification data by querying LLM APIs with logprob support.

This tool queries an OpenAI-compatible API (vLLM, OpenRouter, OpenAI, etc.) and
saves the response with log probabilities for later verification.
"""

import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import click
from openai import OpenAI

from .log_utils import Logger


@click.command()
@click.option(
    "--endpoint",
    required=True,
    help="API endpoint URL (e.g., http://localhost:8000/v1 or https://api.openai.com/v1)",
)
@click.option(
    "--model",
    required=True,
    help="Model name to query (e.g., meta-llama/Llama-3.2-3B-Instruct)",
)
@click.option(
    "--prompt",
    help="Single user prompt (alternative to --messages-file)",
)
@click.option(
    "--messages-file",
    type=click.Path(exists=True),
    help="JSON file containing messages array (alternative to --prompt)",
)
@click.option(
    "--api-key",
    default="dummy",
    help="API key for authentication (default: 'dummy' for local vLLM)",
)
@click.option(
    "--output",
    "-o",
    type=click.Path(),
    help="Output file path (default: verification_data_<timestamp>.json)",
)
@click.option(
    "--temperature",
    default=0.7,
    type=float,
    help="Sampling temperature (default: 0.7)",
)
@click.option(
    "--max-tokens",
    default=500,
    type=int,
    help="Maximum tokens to generate (default: 500)",
)
@click.option(
    "--top-logprobs",
    default=5,
    type=int,
    help="Number of top log probabilities to return (default: 5)",
)
@click.option(
    "--stream/--no-stream",
    default=True,
    help="Use streaming API (default: True)",
)
@click.option(
    "--skip-token-ids",
    is_flag=True,
    default=False,
    help="Skip requesting token IDs (for APIs that don't support return_tokens_as_token_ids)",
)
@click.option(
    "--provider",
    help="Provider to use for OpenRouter (e.g., Fireworks, Together, etc.)",
)
@click.option(
    "--log-file",
    type=click.Path(),
    help="Path to log file for capturing DEBUG-level logs",
)
def cli(
    endpoint: str,
    model: str,
    prompt: str | None,
    messages_file: str | None,
    api_key: str,
    output: str | None,
    temperature: float,
    max_tokens: int,
    top_logprobs: int,
    stream: bool,
    skip_token_ids: bool,
    provider: str | None,
    log_file: str | None,
):
    """
    Generate verification data by querying an LLM API with logprob support.

    Examples:

        # Query local vLLM instance
        logprob-sample --endpoint http://localhost:8000/v1 \\
                       --model meta-llama/Llama-3.2-3B-Instruct \\
                       --prompt "Explain quantum computing"

        # Query OpenRouter
        logprob-sample --endpoint https://openrouter.ai/api/v1 \\
                       --model meta-llama/llama-3.2-3b-instruct \\
                       --api-key $OPENROUTER_API_KEY \\
                       --prompt "Write a haiku about coding"

        # Use messages file for multi-turn conversation
        logprob-sample --endpoint http://localhost:8000/v1 \\
                       --model meta-llama/Llama-3.2-3B-Instruct \\
                       --messages-file conversation.json
    """
    # Set up logging if log file provided
    logger = None
    if log_file:
        logger = Logger(enable_colors=False)  # No colors needed for subprocess
        logger.setup_file_logging(log_file)
        # Also set up basic logging to stderr at INFO level
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            datefmt="%H:%M:%S",
        )

    # Validate input
    if not prompt and not messages_file:
        click.echo("Error: Must provide either --prompt or --messages-file", err=True)
        sys.exit(1)

    if prompt and messages_file:
        click.echo("Error: Cannot provide both --prompt and --messages-file", err=True)
        sys.exit(1)

    # Prepare messages
    if prompt:
        messages = [{"role": "user", "content": prompt}]
    else:
        try:
            with open(messages_file) as f:
                messages_data = json.load(f)
                if isinstance(messages_data, dict) and "messages" in messages_data:
                    messages = messages_data["messages"]
                elif isinstance(messages_data, list):
                    messages = messages_data
                else:
                    click.echo(
                        "Error: Messages file must contain a JSON array or object with 'messages' key",
                        err=True,
                    )
                    sys.exit(1)
        except Exception as e:
            click.echo(f"Error reading messages file: {e}", err=True)
            sys.exit(1)

    # Initialize OpenAI client
    click.echo(f"Connecting to {endpoint}...")
    client = OpenAI(base_url=endpoint, api_key=api_key)

    # Prepare request
    request_data = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "logprobs": True,
        "top_logprobs": top_logprobs,
    }

    # OpenRouter-specific parameters
    if "openrouter" in endpoint.lower():
        provider_config = {"require_parameters": True}
        if provider:
            provider_config["only"] = [provider]
        extra_body = {"provider": provider_config}
    else:
        extra_body = {}

    # Add vLLM-specific parameters if not skipped
    if not skip_token_ids:
        extra_body["return_tokens_as_token_ids"] = True

    request_data["extra_body"] = extra_body

    click.echo(f"Querying model: {model}")
    if provider:
        click.echo(f"Provider: {provider}")
    click.echo(f"Messages: {len(messages)} message(s)")

    try:
        if stream:
            # Streaming response
            response = client.chat.completions.create(**request_data, stream=True)

            # Collect chunks
            chunks = []
            full_content = ""
            collected_logprobs = {"content": []}

            click.echo("\nStreaming response...")
            for chunk in response:
                chunks.append(chunk.model_dump())

                # Accumulate content
                if chunk.choices and chunk.choices[0].delta.content:
                    content_piece = chunk.choices[0].delta.content
                    full_content += content_piece
                    click.echo(content_piece, nl=False)

                # Collect logprobs
                if (
                    chunk.choices
                    and chunk.choices[0].logprobs
                    and chunk.choices[0].logprobs.content
                ):
                    for logprob_item in chunk.choices[0].logprobs.content:
                        collected_logprobs["content"].append(logprob_item.model_dump())

            click.echo("\n")

            # Build final response structure
            response_data = {
                "content": full_content,
                "logprobs": collected_logprobs,
                "chunks": chunks,
            }

            # Store whether logprobs were missing for later check
            missing_logprobs = not collected_logprobs.get("content")
        else:
            # Non-streaming response
            response = client.chat.completions.create(**request_data, stream=False)
            response_dict = response.model_dump()

            full_content = response_dict["choices"][0]["message"]["content"]
            logprobs_data = response_dict["choices"][0]["logprobs"]

            click.echo(f"\nResponse:\n{full_content}\n")

            response_data = {
                "content": full_content,
                "logprobs": logprobs_data,
                "full_response": response_dict,
            }

            # Store whether logprobs were missing for later check
            missing_logprobs = logprobs_data is None

        # Prepare output data - save the actual request we sent
        output_data = {
            "request": request_data.copy(),  # Save the actual request with all parameters
            "response": response_data,
            "metadata": {
                "endpoint": endpoint,
                "timestamp": datetime.utcnow().isoformat(),
                "stream": stream,
            },
        }

        # Determine output file
        if not output:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output = f".verification_results/verification_data_{timestamp}.json"

        output_path = Path(output)

        # Create parent directory if it doesn't exist
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Save to file
        with open(output_path, "w") as f:
            json.dump(output_data, f, indent=2)

        click.echo(f"✓ Verification data saved to: {output_path}")
        click.echo(f"  Response length: {len(full_content)} characters")

        # Safe check for logprobs
        if response_data["logprobs"] is not None and isinstance(response_data["logprobs"], dict):
            logprobs_count = len(response_data["logprobs"].get("content", []))
        else:
            logprobs_count = 0

        click.echo(f"  Log probs collected: {logprobs_count} tokens")

        # Check if logprobs were missing and fail after saving
        if missing_logprobs:
            click.echo("\n" + "=" * 60, err=True)
            click.echo("ERROR: API did not return logprobs data.", err=True)
            click.echo("=" * 60, err=True)
            click.echo("\nThis can happen if:", err=True)
            click.echo("  - The model doesn't support logprobs", err=True)
            click.echo("  - The API provider doesn't support logprobs", err=True)
            if stream:
                click.echo(
                    "  - The API provider doesn't support logprobs in streaming mode", err=True
                )
                click.echo("  - Try using --no-stream instead", err=True)
            click.echo("  - The logprobs parameter was not properly forwarded", err=True)
            click.echo(f"\nEndpoint: {endpoint}", err=True)
            click.echo(f"Model: {model}", err=True)
            click.echo(f"\nResponse saved to: {output_path}", err=True)
            click.echo("Check the 'full_response' field in the JSON for debugging.", err=True)
            sys.exit(1)

    except Exception as e:
        click.echo(f"Error during API call: {e}", err=True)
        sys.exit(1)
    finally:
        # Clean up logger
        if logger:
            logger.close()


if __name__ == "__main__":
    cli()
