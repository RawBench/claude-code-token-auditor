# Add to ~/.bashrc or ~/.zshrc

claude-clean() {
  claude --model sonnet --strict-mcp-config --mcp-config .mcp.json --setting-sources project --tools "Bash,Read,Edit,Grep,Glob" "$@"
}

claude-haiku() {
  claude --model haiku --strict-mcp-config --mcp-config .mcp.json --setting-sources project --tools "Bash,Read,Edit,Grep,Glob" "$@"
}
