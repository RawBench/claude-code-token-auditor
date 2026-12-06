# Add to your PowerShell $PROFILE (`notepad $PROFILE`)

function claude-clean {
    claude --model sonnet --strict-mcp-config --mcp-config .mcp.json --setting-sources project --tools "Bash,Read,Edit,Grep,Glob" @args
}

function claude-haiku {
    claude --model haiku --strict-mcp-config --mcp-config .mcp.json --setting-sources project --tools "Bash,Read,Edit,Grep,Glob" @args
}
