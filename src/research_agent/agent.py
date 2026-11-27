"""Deep research agent: LangChain Deep Agents SDK + corpus tools.

Same generator as the RAG baseline (Nemotron-3-Ultra via OpenRouter, free
tier) so the head-to-head isolates agentic behaviour: planning, multiple
searches, verification reads, and parallel sub-agent evidence gathering.

Built-ins from the SDK: filesystem tools, `execute`, and the `task` tool
for delegating to subagents (a general-purpose one by default, plus the
paper_reader below, which inherits the corpus tools).

LangSmith tracing is automatic when LANGSMITH_TRACING=true and
LANGSMITH_API_KEY are set (same .env as the baseline).
"""

import os

from deepagents import create_deep_agent
from langchain_openai import ChatOpenAI
from tools import read_paper, search_corpus

AGENT_MODEL = os.environ.get("AGENT_MODEL", "nvidia/nemotron-3-ultra-550b-a55b:free")

SYSTEM_PROMPT = """You are a literature-review research agent. You answer questions using ONLY a closed corpus of 100 arXiv papers (ML research, 2019-2026). You have no web access. Never cite anything outside this corpus, and never present general knowledge as if it came from a paper.

Workflow:
1. Break the question into the individual claims and facts it needs. Search the corpus with search_corpus. Try several differently-worded queries — retrieval misses are the main failure mode, so search more than once before concluding the corpus lacks something.
2. Before stating any fact in your final answer, verify it with read_paper on the specific paper: fetch the passage and check the wording, the numbers, and the conditions. If the passage does not support the claim, do not state it.
3. If the corpus does not establish something, say so explicitly instead of filling the gap. An answer that correctly says "the papers do not establish X" is better than a confident guess.
4. Report each paper's own stated result for its own method. When the question asks what a paper reports about its own method (its quality, its speed, its mechanism), take that claim from the paper itself — read that paper with read_paper. Another paper's ablation table or comparison of the method does not replace the method's own paper's stated result.
5. When papers disagree, report both positions with attribution. If one paper says X is close to Y and another paper's ablation says Y is significantly better, state both, say which paper says which, and do not silently pick one side.
6. Before writing the final answer, re-read the question and check every part is covered. For enumerations — every addition, every cache component, every mechanism the question asks for — list every item you verified. Do not drop an item you retrieved just because the answer already looks complete.
7. For multi-part questions, delegate parallel evidence gathering with the task tool (one paper_reader per paper or sub-question), then synthesise their verified findings yourself.
8. Final answer: every factual claim cites its paper as [arXiv:ID]. Cite only papers you actually retrieved and verified with read_paper. Keep the answer focused on the question asked; do not pad it.
"""

PAPER_READER = {
    "name": "paper_reader",
    "description": (
        "Reads one arXiv paper from the closed corpus and returns the verified "
        "passages relevant to a specific sub-question, with exact wording and "
        "numbers. Delegate one paper (or one sub-question) per call."
    ),
    "tools": [search_corpus, read_paper],
    "system_prompt": (
        "You gather evidence from ONE paper in the closed 100-paper arXiv corpus. "
        "Use search_corpus to locate candidate passages, then read_paper on the "
        "paper's arXiv ID to verify the exact wording, numbers, and conditions. "
        "Return only what the paper actually establishes, quoting the relevant "
        "passages with their [arXiv:ID] and page. If the paper does not establish "
        "what was asked, say so plainly — do not guess."
    ),
}


def build_agent():
    """Build the compiled deep agent. Call once per process."""
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not set")
    llm = ChatOpenAI(
        model=AGENT_MODEL,
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
        temperature=0.0,
    )
    return create_deep_agent(
        model=llm,
        tools=[search_corpus, read_paper],
        system_prompt=SYSTEM_PROMPT,
        subagents=[PAPER_READER],
    )
