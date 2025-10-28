#!/usr/bin/env python3
"""
CLI tool for generating verification data by querying LLM APIs with logprob support.

This tool queries an OpenAI-compatible API (vLLM, OpenRouter, OpenAI, etc.) and
saves the response with log probabilities for later verification.
"""

import json
import sys
from datetime import datetime
from pathlib import Path

import click
from openai import OpenAI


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
    default=20,
    type=int,
    help="Number of top log probabilities to return (default: 20)",
)
@click.option(
    "--stream/--no-stream",
    default=True,
    help="Use streaming API (default: True)",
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
        "extra_body": {
            "return_tokens_as_token_ids": True,
        },
    }

    click.echo(f"Querying model: {model}")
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

        # Prepare output data
        output_data = {
            "request": {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            },
            "response": response_data,
            "metadata": {
                "endpoint": endpoint,
                "timestamp": datetime.utcnow().isoformat(),
                "stream": stream,
                "top_logprobs": top_logprobs,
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
        click.echo(
            f"  Log probs collected: {len(response_data['logprobs'].get('content', []))} tokens"
        )

    except Exception as e:
        click.echo(f"Error during API call: {e}", err=True)
        sys.exit(1)


if __name__ == "__main__":
    cli()
