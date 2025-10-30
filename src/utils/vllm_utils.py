"""
Helper utilities for managing vLLM server processes during verification.
"""

import subprocess
import sys
import time
import urllib.request

import click
import psutil


def start_vllm_server(model: str, port: int, verbose: bool = False) -> subprocess.Popen:
    """
    Launch a vLLM OpenAI-compatible server and wait until its health endpoint is ready.
    """
    # Check if the port is already in use
    for conn in psutil.net_connections(kind='inet'):
        if conn.status == 'LISTEN' and conn.laddr.port == port:
            click.echo(f"Error: Port {port} is already in use (PID: {conn.pid})", err=True)
            sys.exit(1)
    
    click.echo(f"\nStarting vLLM server with model {model} on port {port}...")

    cmd = [
        "python",
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        model,
        "--port",
        str(port),
    ]

    if verbose:
        click.echo(f"Command: {' '.join(cmd)}")

    process = subprocess.Popen(
        cmd,
        stdout=None if verbose else subprocess.DEVNULL,
        stderr=None if verbose else subprocess.DEVNULL,
        text=True,
    )

    max_attempts = 60
    for attempt in range(max_attempts):
        try:
            urllib.request.urlopen(f"http://localhost:{port}/health", timeout=1)
            click.echo(f"vLLM server started successfully (PID: {process.pid})")
            return process
        except Exception:
            if process.poll() is not None:
                click.echo("Error: vLLM server process died during startup", err=True)
                sys.exit(1)

            if attempt < max_attempts - 1:
                if attempt == 0:
                    click.echo(
                        "Waiting for vLLM server to start (if you didn't already download the model(s) this may take a while)...",
                        nl=False,
                    )
                elif attempt % 5 == 0:
                    click.echo(".", nl=False)
                time.sleep(2)
            else:
                click.echo("\nError: vLLM server failed to start (timeout)", err=True)
                process.terminate()
                sys.exit(1)

    return process


def kill_vllm_server(process: subprocess.Popen | None, verbose: bool = False) -> None:
    """
    Terminate a previously launched vLLM server process.
    """
    if not process:
        return

    if verbose:
        click.echo(f"\nStopping vLLM server (PID: {process.pid})...")
    process.terminate()

    try:
        process.wait(timeout=10)
        if verbose:
            click.echo("vLLM server stopped successfully")
    except subprocess.TimeoutExpired:
        if verbose:
            click.echo("Force killing vLLM server...")
        process.kill()
        process.wait()
        if verbose:
            click.echo("vLLM server killed")
