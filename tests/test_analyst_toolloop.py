"""Tests for market_analyst and fundamentals_analyst tool-call loop.

MIX-16663: market_analyst and fundamentals_analyst used single-shot chain.invoke()
— if the LLM made tool calls, tool results were discarded and the report was left
empty. This test verifies the multi-turn ToolNode loop pattern handles tool calls
correctly, matching the fix applied in MIX-16531 for social_media/news analysts.

Strategy: patch langgraph.prebuilt.ToolNode before importing the analyst module.
The node function uses `from langgraph.prebuilt import ToolNode` inside the node body.
"""
import unittest
from unittest.mock import MagicMock, patch
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda


def _msg_with_tools(content, tool_calls):
    msg = AIMessage(content=content)
    msg.tool_calls = list(tool_calls)
    return msg


class MarketAnalystToolLoopTests(unittest.TestCase):
    """Verify market_analyst handles tool calls correctly."""

    def test_market_report_populated_after_tool_loop(self):
        """Core regression: before the fix, market_report was '' when
        tool_calls > 0 because tool results were never fed back to the LLM."""
        call_count = [0]

        def chain_logic(messages):
            call_count[0] += 1
            if call_count[0] == 1:
                return _msg_with_tools(
                    "Let me fetch the stock data first.",
                    [{"name": "get_stock_data", "args": {"ticker": "AAPL"}, "id": "call1"}],
                )
            else:
                return AIMessage(
                    content="AAPL shows **bullish momentum**.\n\n| Indicator | Value |\n|------------|-------|\n| RSI | 65 |"
                )

        fake_tool_msg = HumanMessage(
            content="[AAPL] CSV data: price $185, volume 45M."
        )

        mock_tn_instance = MagicMock()
        mock_tn_instance.invoke.return_value = {"messages": [fake_tool_msg]}
        with patch("langgraph.prebuilt.ToolNode", return_value=mock_tn_instance):
            from tradingagents.agents.analysts.market_analyst import (
                create_market_analyst,
            )

            mock_llm = MagicMock()
            mock_llm.bind_tools.return_value = RunnableLambda(chain_logic)

            analyst_node = create_market_analyst(mock_llm)(
                {
                    "trade_date": "2026-05-08",
                    "company_of_interest": "AAPL",
                    "messages": [HumanMessage(content="Analyze AAPL market data")],
                }
            )

        self.assertGreater(len(analyst_node["market_report"]), 0)
        self.assertIn("bullish", analyst_node["market_report"])
        self.assertEqual(call_count[0], 2, "LLM should be called twice (tool loop)")

    def test_direct_response_no_tool_calls(self):
        """When LLM responds without tool calls, report is the content on first call."""
        call_count = [0]

        def chain_logic(messages):
            call_count[0] += 1
            return AIMessage(content="Quick market check — no data fetching needed.")

        with patch("langgraph.prebuilt.ToolNode", return_value=MagicMock()):
            from tradingagents.agents.analysts.market_analyst import (
                create_market_analyst,
            )

            mock_llm = MagicMock()
            mock_llm.bind_tools.return_value = RunnableLambda(chain_logic)

            result = create_market_analyst(mock_llm)(
                {
                    "trade_date": "2026-05-08",
                    "company_of_interest": "TSLA",
                    "messages": [HumanMessage(content="Quick TSLA market check")],
                }
            )

        self.assertGreater(len(result["market_report"]), 0)
        self.assertIn("Quick market check", result["market_report"])
        self.assertEqual(call_count[0], 1, "No tool calls — LLM called exactly once")

    def test_messages_accumulate_across_turns(self):
        """The returned messages array should grow with each turn."""
        call_count = [0]

        def chain_logic(messages):
            call_count[0] += 1
            if call_count[0] == 1:
                return _msg_with_tools(
                    "Fetching indicators.",
                    [{"name": "get_indicators", "args": {"ticker": "MSFT"}, "id": "call1"}],
                )
            else:
                return AIMessage(content="MSFT indicators: RSI 55, MACD crossing up.")

        fake_tool_msg = HumanMessage(content="[MSFT] Indicators computed: rsi=55, macd=0.4.")
        mock_tn_instance = MagicMock()
        mock_tn_instance.invoke.return_value = {"messages": [fake_tool_msg]}
        with patch("langgraph.prebuilt.ToolNode", return_value=mock_tn_instance):
            from tradingagents.agents.analysts.market_analyst import (
                create_market_analyst,
            )

            mock_llm = MagicMock()
            mock_llm.bind_tools.return_value = RunnableLambda(chain_logic)

            result = create_market_analyst(mock_llm)(
                {
                    "trade_date": "2026-05-08",
                    "company_of_interest": "MSFT",
                    "messages": [HumanMessage(content="MSFT indicators analysis")],
                }
            )

        self.assertGreaterEqual(len(result["messages"]), 3)


class FundamentalsAnalystToolLoopTests(unittest.TestCase):
    """Verify fundamentals_analyst handles tool calls correctly."""

    def test_fundamentals_report_populated_after_tool_loop(self):
        """Core regression: before the fix, fundamentals_report was '' when
        tool_calls > 0 because tool results were never fed back to the LLM."""
        call_count = [0]

        def chain_logic(messages):
            call_count[0] += 1
            if call_count[0] == 1:
                return _msg_with_tools(
                    "Let me pull the fundamentals data.",
                    [{"name": "get_fundamentals", "args": {"ticker": "AAPL"}, "id": "call1"}],
                )
            else:
                return AIMessage(
                    content="AAPL fundamentals look **strong**.\n\n| Metric | Value |\n|--------|-------|\n| P/E | 28.5 |"
                )

        fake_tool_msg = HumanMessage(
            content="[AAPL] Fundamentals: Revenue $391B, EPS $6.56."
        )

        mock_tn_instance = MagicMock()
        mock_tn_instance.invoke.return_value = {"messages": [fake_tool_msg]}
        with patch("langgraph.prebuilt.ToolNode", return_value=mock_tn_instance):
            from tradingagents.agents.analysts.fundamentals_analyst import (
                create_fundamentals_analyst,
            )

            mock_llm = MagicMock()
            mock_llm.bind_tools.return_value = RunnableLambda(chain_logic)

            analyst_node = create_fundamentals_analyst(mock_llm)(
                {
                    "trade_date": "2026-05-08",
                    "company_of_interest": "AAPL",
                    "messages": [HumanMessage(content="Analyze AAPL fundamentals")],
                }
            )

        self.assertGreater(len(analyst_node["fundamentals_report"]), 0)
        self.assertIn("strong", analyst_node["fundamentals_report"])
        self.assertEqual(call_count[0], 2, "LLM should be called twice (tool loop)")

    def test_direct_response_no_tool_calls(self):
        """When LLM responds without tool calls, report is the content on first call."""
        call_count = [0]

        def chain_logic(messages):
            call_count[0] += 1
            return AIMessage(content="Fundamentals check complete — no external data needed.")

        with patch("langgraph.prebuilt.ToolNode", return_value=MagicMock()):
            from tradingagents.agents.analysts.fundamentals_analyst import (
                create_fundamentals_analyst,
            )

            mock_llm = MagicMock()
            mock_llm.bind_tools.return_value = RunnableLambda(chain_logic)

            result = create_fundamentals_analyst(mock_llm)(
                {
                    "trade_date": "2026-05-08",
                    "company_of_interest": "TSLA",
                    "messages": [HumanMessage(content="Quick TSLA fundamentals check")],
                }
            )

        self.assertGreater(len(result["fundamentals_report"]), 0)
        self.assertIn("Fundamentals check complete", result["fundamentals_report"])
        self.assertEqual(call_count[0], 1, "No tool calls — LLM called exactly once")

    def test_messages_accumulate_across_turns(self):
        """The returned messages array should grow with each turn."""
        call_count = [0]

        def chain_logic(messages):
            call_count[0] += 1
            if call_count[0] == 1:
                return _msg_with_tools(
                    "Fetching balance sheet.",
                    [{"name": "get_balance_sheet", "args": {}, "id": "call1"}],
                )
            else:
                return AIMessage(content="Balance sheet review: Total assets $350B.")

        fake_tool_msg = HumanMessage(content="[TSLA] Balance sheet: Assets $350B, Liabilities $210B.")
        mock_tn_instance = MagicMock()
        mock_tn_instance.invoke.return_value = {"messages": [fake_tool_msg]}
        with patch("langgraph.prebuilt.ToolNode", return_value=mock_tn_instance):
            from tradingagents.agents.analysts.fundamentals_analyst import (
                create_fundamentals_analyst,
            )

            mock_llm = MagicMock()
            mock_llm.bind_tools.return_value = RunnableLambda(chain_logic)

            result = create_fundamentals_analyst(mock_llm)(
                {
                    "trade_date": "2026-05-08",
                    "company_of_interest": "TSLA",
                    "messages": [HumanMessage(content="TSLA balance sheet analysis")],
                }
            )

        self.assertGreaterEqual(len(result["messages"]), 3)


if __name__ == "__main__":
    unittest.main()
