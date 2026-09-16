import json
import os
import re
from datetime import date, timedelta
from typing import Dict, List

import numpy as np
from dotenv import load_dotenv
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from knowledge_base import load_documents
from mcp_tools import convert_currency, detect_tool_intent, get_weather_forecast

load_dotenv()


class EmbeddingVectorStore:
    """Semantic vector store using sentence-transformers and optional FAISS."""

    def __init__(self, documents):
        self.documents = documents
        self.backend = "tfidf-fallback"
        self.index = None
        self.model = None
        self.openai_client = None
        try:
            provider = os.getenv("EMBEDDING_PROVIDER", "openai").lower()
            if os.getenv("OPENAI_API_KEY") and provider == "openai":
                from openai import OpenAI
                self.openai_client = OpenAI()
                self.matrix = np.asarray(self.openai_client.embeddings.create(
                    model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"),
                    input=[doc.page_content for doc in documents],
                ).data, dtype=object)
                self.matrix = np.asarray([item.embedding for item in self.matrix], dtype="float32")
                self.backend = "openai-embeddings+numpy"
                return
            if provider != "local":
                raise RuntimeError("No local embedding provider configured")
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(os.getenv("LOCAL_EMBEDDING_MODEL", "all-MiniLM-L6-v2"))
            self.matrix = np.asarray(self.model.encode([doc.page_content for doc in documents], normalize_embeddings=True), dtype="float32")
            try:
                import faiss
                self.index = faiss.IndexFlatIP(self.matrix.shape[1])
                self.index.add(self.matrix)
                self.backend = "sentence-transformers+faiss"
            except ImportError:
                self.backend = "sentence-transformers+numpy"
        except Exception:
            self._use_tfidf()

    def _use_tfidf(self):
        self.openai_client = None
        self.model = None
        self.index = None
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.matrix = self.vectorizer.fit_transform([doc.page_content for doc in self.documents])
        self.backend = "tfidf-fallback"

    def similarity_search(self, query: str, k: int = 5):
        if self.openai_client is not None:
            try:
                query_vector = np.asarray(self.openai_client.embeddings.create(
                    model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"), input=[query]
                ).data[0].embedding, dtype="float32")
                scores = np.asarray(query_vector @ self.matrix.T).flatten()
                indices = np.argsort(scores)[::-1][:k]
                matches = [(self.documents[index], float(scores[index])) for index in indices if scores[index] >= 0.05]
            except Exception:
                self._use_tfidf()
                return self.similarity_search(query, k)
        elif self.model is not None:
            query_vector = self.model.encode([query], normalize_embeddings=True).astype("float32")
            if self.index is not None:
                scores, indices = self.index.search(query_vector, min(k, len(self.documents)))
                matches = [(self.documents[index], float(score)) for index, score in zip(indices[0], scores[0]) if index >= 0 and score >= 0.18]
            else:
                scores = np.asarray(query_vector @ self.matrix.T).flatten()
                indices = np.argsort(scores)[::-1][:k]
                matches = [(self.documents[index], float(scores[index])) for index in indices if scores[index] >= 0.05]
        else:
            query_vector = self.vectorizer.transform([query])
            scores = cosine_similarity(query_vector, self.matrix).flatten()
            indices = np.argsort(scores)[::-1][:k]
            matches = [(self.documents[index], float(scores[index])) for index in indices if scores[index] > 0]
        return [document for document, _ in matches]

    def has_relevant_context(self, query: str, threshold: float = 0.03) -> bool:
        """Reject weak lexical matches instead of treating them as grounded context."""
        if self.openai_client is not None:
            try:
                query_vector = np.asarray(self.openai_client.embeddings.create(
                    model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"), input=[query]
                ).data[0].embedding, dtype="float32")
                return float(np.max(query_vector @ self.matrix.T)) >= threshold
            except Exception:
                self._use_tfidf()

        if self.model is not None:
            query_vector = self.model.encode([query], normalize_embeddings=True).astype("float32")
            return float(np.max(query_vector @ self.matrix.T)) >= threshold

        scores = cosine_similarity(self.vectorizer.transform([query]), self.matrix).flatten()
        return bool(scores.size and float(np.max(scores)) >= threshold)


class TravelAssistant:
    def __init__(self, data_dir: str = "data/kb"):
        self.documents = load_documents(data_dir)
        if not self.documents:
            raise ValueError("No knowledge-base documents found.")
        self.vectorstore = EmbeddingVectorStore(self.documents)
        self.model = self._build_llm()

    def _build_llm(self):
        if not os.getenv("OPENAI_API_KEY"):
            return None
        try:
            from langchain_openai import ChatOpenAI
            return ChatOpenAI(model=os.getenv("MODEL_NAME", "gpt-4o-mini"), temperature=0.2)
        except Exception:
            return None

    def retrieve(self, query: str, k: int = 5):
        return self.vectorstore.similarity_search(query, k)

    def answer(self, query: str, conversation: List[Dict[str, str]] | None = None, preferences: Dict[str, object] | None = None) -> str:
        conversation = conversation or []
        effective_query = self._effective_query(query, conversation, preferences)
        tool_query = self._tool_query(query, effective_query)
        tools = self._run_tools(tool_query)
        if not tools and self._is_preference_statement(query):
            return self._preference_response(query, preferences)
        if not tools and re.search(r"\bcapital\s+of\b", query, re.IGNORECASE) and "singapore" not in query.lower():
            return "## Information unavailable\n\nThe Singapore knowledge base does not contain enough information to answer that question. Please ask about Singapore attractions, neighborhoods, transport, food, itineraries, weather, or currency conversion."
        needs_knowledge = self._needs_knowledge(query, tools)
        destination = self._extract_destination(effective_query)
        docs = []
        if needs_knowledge and destination.casefold() == "singapore":
            context_query = effective_query
            docs = self.retrieve(context_query)
        elif needs_knowledge and destination.casefold() != "singapore":
            docs = []
        if not tools and not self.vectorstore.has_relevant_context(effective_query):
            return "## Information unavailable\n\nThe Singapore knowledge base does not contain enough information to answer that question. Please ask about Singapore attractions, neighborhoods, transport, food, itineraries, weather, or currency conversion."
        # Tool-only responses and unsupported questions must not be expanded by the LLM.
        # This preserves the routing decision and prevents unsupported claims.
        if not needs_knowledge or not docs:
            return self._fallback_answer(query, conversation, docs, tools)
        if self._is_itinerary_request(query):
            return self._fallback_answer(query, conversation, docs, tools, effective_query)
        if self.model is not None:
            response = self._llm_answer(query, conversation, docs, tools)
            if response:
                return response
        return self._fallback_answer(query, conversation, docs, tools, effective_query)

    def _tool_query(self, query: str, effective_query: str) -> str:
        """Keep explicit current-turn tool requests isolated from stale chat history."""
        if re.search(r"\b(my|the)\s+budget\b", query, re.IGNORECASE):
            return effective_query
        current_intents = detect_tool_intent(query)
        if current_intents:
            return query
        return query

    def _effective_query(self, query: str, conversation: List[Dict[str, str]], preferences=None) -> str:
        """Resolve short follow-ups against recent user preferences."""
        context = self._conversation_context(conversation[:-1])
        selected = ""
        if preferences:
            selected = "User-selected trip preferences: " + ", ".join(f"{key}={value}" for key, value in preferences.items() if value not in (None, "", 0))
        return "\n".join(part for part in (selected, context, query) if part)

    def _needs_knowledge(self, query: str, tools: Dict[str, dict]) -> bool:
        """Use RAG for destination or combined planning questions, not tool-only requests."""
        lower = query.lower()
        if not tools:
            return True
        planning_terms = [
            "itinerary", "attraction", "neighborhood", "transport", "restaurant",
            "food", "family trip", "family with", "activity", "plan a trip",
            "plan my trip", "plan the trip", "recommend", "suggest activities",
            "indoor alternatives", "outdoor attractions",
        ]
        return any(term in lower for term in planning_terms)

    def _is_preference_statement(self, query: str) -> bool:
        lower = query.lower()
        has_budget = bool(re.search(r"budget\s*(?:is|of|:)?\s*\d", lower))
        has_duration = bool(re.search(r"(?:length|duration|stay|trip)\s*(?:is|of|:)?\s*\d+\s*day", lower))
        preference_terms = [
            "we enjoy", "i enjoy", "we like", "i like", "we prefer", "i prefer",
            "do not like", "don't like", "avoid", "traveling with", "travelling with",
            "with my family", "family trip", "interested in",
        ]
        return has_budget or has_duration or any(term in lower for term in preference_terms)

    def _preference_response(self, query: str, preferences=None) -> str:
        budget = self._extract_amount(query)
        currency = self._extract_currency(query, "from") if budget is not None else None
        duration_value = self._extract_duration(query) if re.search(r"\b(?:length|duration|stay|trip)\b|\b\d+\s*[- ]?day", query, re.IGNORECASE) else None
        if duration_value == 3 and preferences and preferences.get("trip_days") and not re.search(r"\b\d+\s*[- ]?day", query, re.IGNORECASE):
            duration_value = int(preferences["trip_days"])
        lines = ["## Preferences saved", "I will use these preferences for your next travel-planning request:"]
        if duration_value:
            lines.append(f"- Trip length: {duration_value} days")
        if budget is not None:
            lines.append(f"- Budget: {budget:g} {currency}")
        if query.strip() and budget is None:
            destination_match = re.search(r"trip\s+to\s+([A-Za-z][A-Za-z ]+?)(?:\s+with\s+|\.|$)", query, re.IGNORECASE)
            if destination_match:
                lines.append(f"- Destination: {destination_match.group(1).strip()}")
            if "with my family" in query.lower() or "family" in query.lower():
                lines.append("- Travelers: Family")
            if not destination_match and "family" not in query.lower() and not duration_value:
                lines.append(f"- Preferences: {query.strip()}")
        elif query.strip() and any(term in query.lower() for term in ["enjoy", "like", "prefer", "avoid", "family", "interested"]):
            lines.append(f"- Preferences: {query.strip()}")
        lines.append("")
        lines.append("Ask me to create or update the itinerary when you are ready.")
        return "\n".join(lines)

    def _run_tools(self, query: str) -> Dict[str, dict]:
        outputs = {}
        for tool_name in detect_tool_intent(query):
            if tool_name == "weather":
                start_date = self._next_week_start() if "next week" in query.lower() else None
                outputs["weather"] = self._parse_tool_result(get_weather_forecast(
                    self._extract_destination(query),
                    days=self._extract_duration(query),
                    start_date=start_date,
                ))
            elif tool_name == "currency":
                amount = self._extract_amount(query)
                if amount is None:
                    outputs["currency"] = {"ok": False, "source": "MCP Currency Tool", "error": "Please provide an amount and currencies, for example: convert 100 USD to SGD."}
                else:
                    outputs["currency"] = self._parse_tool_result(convert_currency(amount, self._extract_currency(query, "from"), self._extract_currency(query, "to")))
        return outputs

    def _next_week_start(self):
        today = date.today()
        days_until_next_monday = (7 - today.weekday()) or 7
        return (today + timedelta(days=days_until_next_monday)).isoformat()

    def _parse_tool_result(self, value: str) -> dict:
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return {"ok": False, "source": "MCP", "error": "The MCP tool returned an invalid response."}

    def _llm_answer(self, query, conversation, docs, tools):
        try:
            from langchain_core.prompts import ChatPromptTemplate
            prompt = ChatPromptTemplate.from_messages([
                ("system", "You are a grounded Singapore travel assistant. Use only retrieved knowledge for stable destination facts. Use MCP results only for current weather and currency. Never invent missing facts. Clearly label Knowledge-base facts, MCP current information, and AI recommendations. Preserve user preferences from conversation. If no retrieved context supports a factual answer, say that the knowledge base does not contain enough information."),
                ("human", "Conversation: {history}\nQuestion: {question}\nRetrieved chunks with sources: {knowledge}\nMCP results: {tools}\nProvide a clear structured answer."),
            ])
            messages = prompt.format_messages(history=str(conversation[-8:]), question=query, knowledge=self._format_sources(docs), tools=json.dumps(tools))
            response = self.model.invoke(messages).content
            if docs:
                sources = "\n".join(
                    f"- [{doc.metadata.get('title', 'Source')}]({doc.metadata.get('url', '')})"
                    for doc in docs
                )
                if "Knowledge-base facts" not in response:
                    response = f"### Knowledge-base facts\n\n{response}"
                response = f"{response}\n\n### Sources\n{sources}"
            return response
        except Exception:
            return None

    def _fallback_answer(self, query, conversation, docs, tools, planning_query=None):
        if not docs and not tools:
            return "## Information unavailable\n\nThe knowledge base does not contain enough information to answer that question. Please ask about Singapore attractions, neighborhoods, transport, food, itineraries, weather, or currency conversion."
        response = ["## Travel Assistant Response"]
        if not docs and tools and self._needs_knowledge(query, tools):
            response.append(f"### Knowledge-base scope\nThe local RAG knowledge base currently covers Singapore only, so destination facts for {self._extract_destination(query)} were not added.")
        if docs:
            response.append("### Knowledge-base facts")
            for doc in docs:
                source = doc.metadata.get("title", "Source")
                url = doc.metadata.get("url", "")
                text = " ".join(doc.page_content.split())
                response.append(f"- {text[:450]}\n  Source: [{source}]({url})")
        if "weather" in tools:
            response.extend(["### MCP current weather", self._weather_text(tools["weather"])])
        if "currency" in tools:
            response.extend(["### MCP current currency", self._currency_text(tools["currency"])])
        if self._is_itinerary_request(query) and docs:
            response.extend(self._itinerary(planning_query or query, docs, tools, conversation))
        elif docs:
            response.extend(["### AI recommendation", "Use the retrieved facts above as the basis for your plan. I can turn them into a day-by-day itinerary if you provide trip length, preferences, and weather or budget constraints."])
        return "\n\n".join(response)

    def _itinerary(self, query, docs, tools, conversation):
        duration = self._extract_duration(query)
        forecast = tools.get("weather", {}).get("conditions", [])[:duration]
        preferences = self._conversation_context(conversation)
        plans = self._build_plan_options(docs)
        result = ["### Weather-aware AI recommendation", f"Here is a {duration}-day plan grounded in the itinerary and indoor/outdoor guidance in the knowledge base."]
        if preferences:
            result.append(f"I kept these preferences in mind: {preferences}.")
        for day_number in range(1, duration + 1):
            outdoor, indoor = plans[(day_number - 1) % len(plans)]
            condition = forecast[day_number - 1] if day_number <= len(forecast) else {}
            rain = condition.get("rain_chance_pct", 0)
            chosen = indoor if rain >= 50 else outdoor
            alternate = indoor if chosen == outdoor else outdoor
            note = f"Forecast rain probability: {rain}%." if condition else "No current forecast was available."
            result.append(f"**Day {day_number}:** {chosen}. {note} If conditions change, use {alternate} instead.")
        return result

    def _build_plan_options(self, docs):
        content = " ".join(doc.page_content for doc in docs).lower()
        options = []
        pairs = [
            (("marina bay" in content or "gardens by the bay" in content), "Marina Bay and Gardens by the Bay", "National Gallery Singapore or an indoor museum"),
            (("chinatown" in content or "little india" in content), "Chinatown, Little India, and Kampong Glam", "covered heritage venues or a food centre"),
            (("sentosa" in content or "shopping" in content), "Sentosa, local food, and shopping", "an aquarium, museum, or covered shopping centre"),
            (("transport" in content or "mrt" in content), "a flexible neighborhood day using MRT-connected attractions", "museums and covered attractions near an MRT station"),
        ]
        for available, outdoor, indoor in pairs:
            if available:
                options.append((outdoor, indoor))
        return options or [("retrieved outdoor attractions", "retrieved indoor attractions")]

    def _weather_text(self, result):
        if not result.get("ok", True):
            return f"The weather MCP tool was unavailable: {result.get('error', 'unknown error')}"
        current = result.get("current", {})
        lines = [
            f"**{result.get('city', 'Singapore')}**",
            f"- Current temperature: {current.get('temperature_2m', 'N/A')}°C",
            f"- Humidity: {current.get('relative_humidity_2m', 'N/A')}%",
            f"- Precipitation now: {current.get('precipitation', 'N/A')} mm",
            "",
            "| Date | High | Low | Rain probability |",
            "|---|---:|---:|---:|",
        ]
        for condition in result.get("conditions", []):
            lines.append(
                f"| {condition.get('date', 'N/A')} | {condition.get('high_c', 'N/A')}°C | "
                f"{condition.get('low_c', 'N/A')}°C | {condition.get('rain_chance_pct', 'N/A')}% |"
            )
        lines.append(f"\n_Source: {result.get('source', 'MCP Weather Tool')} | Retrieved: {result.get('retrieved_at', 'N/A')}_")
        return "\n".join(lines)

    def _currency_text(self, result):
        if not result.get("ok", True):
            return f"The currency MCP tool was unavailable: {result.get('error', 'unknown error')}"
        amount = result.get("amount", "N/A")
        from_currency = result.get("from_currency", "")
        to_currency = result.get("to_currency", "")
        converted = result.get("converted_amount", "N/A")
        rate = result.get("rate_used", "N/A")
        return "\n".join([
            f"**{amount} {from_currency} = {converted} {to_currency}**",
            f"- Exchange rate: 1 {from_currency} = {rate} {to_currency}",
            f"- Source: {result.get('source', 'MCP Currency Tool')}",
            f"- Retrieved: {result.get('retrieved_at', 'N/A')}",
        ])

    def _format_sources(self, docs):
        return "\n\n".join(f"{doc.metadata.get('title')} ({doc.metadata.get('url')})\n{doc.page_content}" for doc in docs)

    def _conversation_context(self, conversation):
        remembered = []
        for message in conversation[-10:]:
            if message.get("role") != "user":
                continue
            content = message.get("content", "").strip()
            lower = content.lower()
            is_preference = self._is_preference_statement(content)
            is_planning_preference = any(phrase in lower for phrase in [
                "i am planning", "i'm planning", "we are planning", "we're planning",
                "travelling with", "traveling with",
            ])
            is_old_request = any(term in lower for term in [
                "weather", "forecast", "convert", "currency", "itinerary", "plan a", "plan the trip",
            ])
            if (is_preference or is_planning_preference) and not is_old_request:
                remembered.append(content)
        return " ".join(remembered)

    def _is_itinerary_request(self, query):
        lower = query.lower()
        return any(word in lower for word in ["itinerary", "trip plan", "plan a", "plan the trip", "plan trip", "update the itinerary", "day trip", "day-by-day"])

    def _extract_amount(self, query):
        amount_patterns = [
            r"(?:budget|spend|cost|have)\s*(?:is|of|:)?\s*(?:\$)?\s*(\d+(?:,\d{3})*(?:\.\d+)?)\s*(?:usd|sgd|inr|eur|gbp|aud|jpy)?",
            r"(?:usd|sgd|inr|eur|gbp|aud|jpy)\s*(\d+(?:,\d{3})*(?:\.\d+)?)",
            r"(\d+(?:,\d{3})*(?:\.\d+)?)\s*(?:usd|sgd|inr|eur|gbp|aud|jpy)",
        ]
        for pattern in amount_patterns:
            match = re.search(pattern, query, re.IGNORECASE)
            if match:
                return float(match.group(1).replace(",", ""))
        return None

    def _extract_duration(self, query):
        matches = re.findall(r"(?:length|duration|stay|trip|for)?\s*(?:is|of)?\s*(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s*[- ]?day", query, re.IGNORECASE)
        match = matches[-1] if matches else None
        if match:
            value = match.lower()
            number_words = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
            return max(1, min(int(value) if value.isdigit() else number_words[value], 16))
        selected = re.findall(r"trip_days\s*=\s*(\d+)", query, re.IGNORECASE)
        if selected:
            return max(1, min(int(selected[-1]), 16))
        return 3

    def _extract_destination(self, query):
        selected = re.search(r"destination\s*=\s*([^,\n]+)", query, re.IGNORECASE)
        if selected:
            return selected.group(1).strip()
        matches = re.findall(r"\b(?:to|in|for)\s+([A-Z][A-Za-z]*(?:\s+[A-Z][A-Za-z]*)*)", query)
        destination = matches[-1].strip() if matches else "Singapore"
        ignored = {"the weather", "my budget", "the trip", "a trip"}
        return "Singapore" if destination.lower() in ignored else destination

    def _extract_currency(self, query, direction):
        upper = query.upper()
        currencies = ["INR", "SGD", "USD", "EUR", "GBP", "AUD", "JPY"]
        if direction == "from":
            match = re.search(r"(?:FROM\s+)?(" + "|".join(currencies) + r")\b", upper)
            return match.group(1) if match else "INR"
        match = re.search(r"(?:TO|IN)\s+(" + "|".join(currencies) + r")\b", upper)
        return match.group(1) if match else "SGD"
