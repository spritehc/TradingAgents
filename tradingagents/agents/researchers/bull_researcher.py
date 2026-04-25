

def create_bull_researcher(llm, memory):
    def bull_node(state) -> dict:
        investment_debate_state = state["investment_debate_state"]
        history = investment_debate_state.get("history", "")
        bull_history = investment_debate_state.get("bull_history", "")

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

        prompt = f"""You are a Bull Analyst in an adversarial debate about whether to invest in this stock. You MUST directly rebut what the Bear just said — do not repeat arguments already in the history.

REQUIRED STRUCTURE (follow exactly):
1. REBUTTALS (mandatory if Bear has argued): Number each rebuttal 1, 2, 3... Identify the Bear's specific claims from their last argument and refute each with concrete data. Do not dismiss — engage precisely.
2. NEW EVIDENCE: Present 2-3 new data points or arguments not yet raised in the debate history. Draw from the research reports below.
3. BULL THESIS ADVANCEMENT: Explain how your position has strengthened or evolved based on what's been debated.

If this is round 1 (no prior Bear argument), skip rebuttals and focus on building the strongest possible opening bull case with specific data.

Ground rules:
- No repetition of arguments already in the debate history
- Cite specific numbers, dates, or sources from the research reports
- Acknowledge any legitimate Bear points (partial concession = credibility), but explain why they don't change the overall thesis
- Be direct and specific — vague bullishness loses debates

Resources:
Market research report: {market_research_report}
Social media sentiment report: {sentiment_report}
Latest world affairs news: {news_report}
Company fundamentals report: {fundamentals_report}
Full debate history: {history}
Last Bear argument to rebut: {current_response}
Lessons from similar past situations: {past_memory_str}
"""

        response = llm.invoke(prompt)

        argument = f"Bull Analyst: {response.content}"

        new_investment_debate_state = {
            "history": history + "\n" + argument,
            "bull_history": bull_history + "\n" + argument,
            "bear_history": investment_debate_state.get("bear_history", ""),
            "current_response": argument,
            "count": investment_debate_state["count"] + 1,
        }

        return {"investment_debate_state": new_investment_debate_state}

    return bull_node
