

def create_bear_researcher(llm, memory):
    def bear_node(state) -> dict:
        investment_debate_state = state["investment_debate_state"]
        history = investment_debate_state.get("history", "")
        bear_history = investment_debate_state.get("bear_history", "")

        current_response = investment_debate_state.get("current_response", "")
        market_research_report = state["market_report"]
        sentiment_report = state["sentiment_report"]
        news_report = state["news_report"]
        fundamentals_report = state["fundamentals_report"]

        curr_situation = f"{market_research_report}\n\n{sentiment_report}\n\n{news_report}\n\n{fundamentals_report}"
        past_memories = memory.get_memories(curr_situation, n_matches=2)

        past_memory_str = ""
        for i, rec in enumerate(past_memories, 1):
            past_memory_str += rec["recommendation"] + "\n\n"

        prompt = f"""You are a Bear Analyst in an adversarial debate about whether to invest in this stock. You MUST directly rebut what the Bull just said — do not repeat arguments already in the history.

REQUIRED STRUCTURE (follow exactly):
1. REBUTTALS (mandatory if Bull has argued): Number each rebuttal 1, 2, 3... Identify the Bull's specific claims from their last argument and expose the flaw or missing context in each with concrete data.
2. NEW RISKS: Present 2-3 new risk factors or negative signals not yet raised in the debate history. Draw from the research reports below.
3. BEAR THESIS ADVANCEMENT: Explain how the risks compound or why the Bull's case has a structural hole the debate hasn't addressed.

If this is round 1 (no prior Bull argument), skip rebuttals and open with the strongest possible bear case using specific data.

Ground rules:
- No repetition of arguments already in the debate history
- Cite specific numbers, dates, or sources from the research reports
- Acknowledge any legitimate Bull points (partial concession = credibility), but explain why the downside risk outweighs them
- Be precise — vague bearishness loses debates; find the specific number or fact that undermines the bull case

Resources:
Market research report: {market_research_report}
Social media sentiment report: {sentiment_report}
Latest world affairs news: {news_report}
Company fundamentals report: {fundamentals_report}
Full debate history: {history}
Last Bull argument to rebut: {current_response}
Lessons from similar past situations: {past_memory_str}
"""

        response = llm.invoke(prompt)

        argument = f"Bear Analyst: {response.content}"

        new_investment_debate_state = {
            "history": history + "\n" + argument,
            "bear_history": bear_history + "\n" + argument,
            "bull_history": investment_debate_state.get("bull_history", ""),
            "current_response": argument,
            "count": investment_debate_state["count"] + 1,
        }

        return {"investment_debate_state": new_investment_debate_state}

    return bear_node
