"""MCP server for ClawBio RNA-seq DE skill.

This MCP server exposes the ClawBio RNA-seq differential expression skill
to any MCP-compatible client (e.g., Claude Desktop, Open Science Desktop).

Tools provided:
  - list_skills: List available ClawBio skills
  - run_rnaseq_de: Run the RNA-seq DE analysis
  - prepare_inputs: Prepare validated input contract from count matrix + clinical data

Usage (MCP configuration):
  Add to your MCP config:
  {
    "mcpServers": {
      "clawbio": {
        "command": "python3",
        "args": ["-m", "biomedical_executor.coscientist.clawbio_mcp_server"]
      }
    }
  }
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent, ImageContent, EmbeddedResource

server = Server("clawbio")


def _check_clawbio():
    try:
        import clawbio
        return True
    except ImportError:
        return False


def _get_skill_script():
    """Get the path to the bundled rnaseq_de.py script."""
    try:
        import importlib.resources
        return str(importlib.resources.files("clawbio").joinpath(
            "skills", "rnaseq-de", "rnaseq_de.py"
        ))
    except Exception:
        return None


@server.list_resources()
async def handle_list_resources():
    return []


@server.read_resource()
async def handle_read_resource(uri: str):
    return


@server.list_tools()
async def handle_list_tools():
    """List available ClawBio tools."""
    return [
        Tool(
            name="list_clawbio_skills",
            description="List all available ClawBio skills installed in the environment",
            inputSchema={"type": "object", "properties": {}},
        ),
        Tool(
            name="run_rnaseq_de",
            description=(
                "Run the ClawBio RNA-seq differential expression skill. "
                "Requires a log2(count+1) count matrix TSV and a clinical/biospecimen TSV. "
                "The skill validates the input contract (integer count recovery, sample size) "
                "and runs PyDESeq2-backed DE analysis."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "counts_path": {
                        "type": "string",
                        "description": "Path to gene-by-sample log2(count+1) TSV count matrix (gene_id as first column)",
                    },
                    "clinical_path": {
                        "type": "string",
                        "description": "Path to clinical/biospecimen TSV with sample_barcode and sample_type columns",
                    },
                    "out_dir": {
                        "type": "string",
                        "description": "Output directory for results",
                    },
                    "factor": {
                        "type": "string",
                        "description": "Factor column name in clinical data (default: sample_type)",
                        "default": "sample_type",
                    },
                    "tumor_value": {
                        "type": "string",
                        "description": "Label for tumor group (default: Primary Tumor)",
                        "default": "Primary Tumor",
                    },
                    "normal_value": {
                        "type": "string",
                        "description": "Label for normal group (default: Solid Tissue Normal)",
                        "default": "Solid Tissue Normal",
                    },
                    "backend": {
                        "type": "string",
                        "description": "DE backend (default: pydeseq2)",
                        "default": "pydeseq2",
                    },
                },
                "required": ["counts_path", "clinical_path", "out_dir"],
            },
        ),
        Tool(
            name="prepare_clawbio_inputs",
            description=(
                "Prepare validated count and metadata inputs for ClawBio RNA-seq DE. "
                "Validates that the matrix is log2(count+1) of integer counts, "
                "recovers raw counts, and joins samples using TCGA barcodes."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "matrix_path": {
                        "type": "string",
                        "description": "Path to gene-by-sample log2(count+1) TSV matrix",
                    },
                    "clinical_path": {
                        "type": "string",
                        "description": "Path to clinical/biospecimen TSV",
                    },
                    "out_dir": {
                        "type": "string",
                        "description": "Output directory for prepared inputs",
                    },
                    "factor": {
                        "type": "string",
                        "description": "Factor column name",
                        "default": "sample_type",
                    },
                },
                "required": ["matrix_path", "clinical_path", "out_dir"],
            },
        ),
    ]


@server.call_tool()
async def handle_call_tool(name: str, arguments: dict[str, Any]) -> list[TextContent | ImageContent | EmbeddedResource]:
    """Handle tool calls from MCP client."""
    
    if name == "list_clawbio_skills":
        skills = {}
        if _check_clawbio():
            skills["rnaseq-de"] = {
                "path": _get_skill_script(),
                "backend": "pydeseq2",
                "description": "RNA-seq differential expression with PyDESeq2 backend",
            }
        return [TextContent(
            type="text",
            text=json.dumps({"available_skills": skills, "clawbio_installed": _check_clawbio()}, indent=2)
        )]
    
    elif name == "run_rnaseq_de":
        counts_path = arguments.get("counts_path")
        clinical_path = arguments.get("clinical_path")
        out_dir = arguments.get("out_dir")
        factor = arguments.get("factor", "sample_type")
        tumor_value = arguments.get("tumor_value", "Primary Tumor")
        normal_value = arguments.get("normal_value", "Solid Tissue Normal")
        backend = arguments.get("backend", "pydeseq2")
        
        if not _check_clawbio():
            return [TextContent(type="text", text=json.dumps({
                "error": "ClawBio is not installed. Run 'pip install clawbio>=0.5,<0.6'",
                "status": "failed"
            }))]
        
        # Import the fixed clawbio_de module
        import importlib
        from pipeline.biomedical_executor.coscientist.clawbio_de import run as clawbio_run
        
        result = clawbio_run(
            matrix_path=counts_path,
            clinical_path=clinical_path,
            out_dir=out_dir,
            factor=factor,
            contrast=(tumor_value, normal_value),
            log=lambda msg: print(f"[CLAWBIO] {msg}", file=sys.stderr),
        )
        
        result_dict = result.to_dict()
        return [TextContent(type="text", text=json.dumps(result_dict, indent=2, default=str))]
    
    elif name == "prepare_clawbio_inputs":
        matrix_path = arguments.get("matrix_path")
        clinical_path = arguments.get("clinical_path")
        out_dir = arguments.get("out_dir")
        factor = arguments.get("factor", "sample_type")
        
        if not _check_clawbio():
            return [TextContent(type="text", text=json.dumps({
                "error": "ClawBio is not installed",
                "status": "failed"
            }))]
        
        from pipeline.biomedical_executor.coscientist.prepare_clawbio_inputs import main as prep_main
        
        try:
            rc = prep_main([
                "--matrix", matrix_path,
                "--clinical", clinical_path,
                "--out-dir", out_dir,
                "--factor", factor,
            ])
            manifest_path = Path(out_dir) / "input_manifest.json"
            if manifest_path.exists():
                return [TextContent(type="text", text=manifest_path.read_text())]
            return [TextContent(type="text", text=json.dumps({"status": "completed", "rc": rc}, indent=2))]
        except Exception as e:
            return [TextContent(type="text", text=json.dumps({
                "error": f"prepare_clawbio_inputs failed: {type(e).__name__}: {e}",
                "status": "failed"
            }))]
    
    else:
        return [TextContent(type="text", text=f"Unknown tool: {name}")]


def main():
    """Run the MCP server."""
    import asyncio
    from mcp.server.stdio import stdio_server
    server = server
    
    async def run():
        async with stdio_server() as (read_stream, write_stream):
            await server.run(read_stream, write_stream, server.initialize_request())
    
    asyncio.run(run())


if __name__ == "__main__":
    main()