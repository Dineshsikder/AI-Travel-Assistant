# AI Travel Planning Assistant

This project implements the assignment brief as a context-aware Singapore travel assistant. It combines a document RAG pipeline for stable destination facts with two MCP-compatible tools for current weather and currency data.

## Project status

The application is a working coursework prototype. The Singapore RAG knowledge base, OpenAI/local embedding paths, MCP weather and currency integrations, Streamlit UI, conversation memory, and itinerary PDF export are implemented. External API access is optional at runtime because the application has a deterministic retrieval fallback.

## Project structure

```text
.
├── app.py                              # Streamlit UI and trip controls
├── travel_agent.py                     # Retrieval, routing, memory, and responses
├── knowledge_base.py                   # Source loading, chunking, and metadata
├── mcp_server.py                       # JSON-RPC stdio MCP-compatible server
├── mcp_tools.py                        # Application-side MCP client and intent routing
├── requirements.txt                    # Python dependencies
├── .env.example                        # Safe configuration template
├── .gitignore                          # Local secrets and generated files
├── data/kb/                            # Local Singapore knowledge-base documents
│   ├── singapore_wikivoyage.txt
│   ├── singapore_essential_info.txt
│   └── singapore_itineraries.txt
```

Generated or private files such as `.env`, `.venv/`, `__pycache__/`, and `.streamlit/` are intentionally excluded from source control.

## Requirements

- Python 3.10 or newer
- Internet access for Open-Meteo weather and Frankfurter currency requests
- An OpenAI API key with available quota for OpenAI embeddings and optional LLM responses
- A browser for the Streamlit interface

The app can run without an OpenAI key using the local deterministic fallback, but full semantic retrieval requires a working embedding backend.

## Architecture

1. `knowledge_base.py` loads three public-source documents, splits them into paragraph-based chunks, and preserves source title, URL, file, and chunk metadata.
2. `travel_agent.py` uses OpenAI embeddings when `OPENAI_API_KEY` and `EMBEDDING_PROVIDER=openai` are configured. It supports a local Sentence Transformers option, FAISS when available, and a deterministic TF-IDF fallback.
3. `mcp_server.py` exposes `weather_forecast` and `currency_convert` through JSON-RPC over stdio with `initialize`, `tools/list`, and `tools/call` methods.
4. `mcp_tools.py` invokes the MCP server. Weather uses Open-Meteo and currency uses Frankfurter.
5. `travel_agent.py` combines retrieved chunks, current MCP results, and recent user messages. It labels knowledge-base facts, MCP information, and AI recommendations separately.
6. `app.py` provides the Streamlit chat interface and sidebar controls for destination, trip length, budget, currency, and interests.

The local RAG knowledge base covers Singapore. Weather can be requested for a dynamically entered destination when the weather provider can geocode it; the assistant does not present Singapore facts as facts about another destination.

## Knowledge sources

The local knowledge base contains material based on at least three public travel resources:

- [Wikivoyage Singapore](https://en.wikivoyage.org/wiki/Singapore)
- [Visit Singapore essential travel information](https://www.visitsingapore.com/travel-tips/essential-travel-information/)
- [Visit Singapore itineraries](https://www.visitsingapore.com/travel-tips/travelling-to-singapore/itineraries/)

The source files are in `data/kb`. Review each source's reuse terms before redistributing extracted content.

## MCP tools

- `weather_forecast`: retrieves current conditions and a forecast with temperature, weather code, and rain probability. It accepts destination, duration, and an optional start date.
- `currency_convert`: retrieves a current exchange rate and converts an amount between currencies.

Tools are selected from the current user request, called through the local MCP-compatible server, and included in responses with their provider and retrieval timestamp. Network or provider failures are reported instead of being replaced with fabricated values.

## Routing behavior

| User request | Information path |
|---|---|
| Attractions, neighborhoods, transport, food, indoor activities | RAG knowledge base |
| Weather or forecast only | Weather MCP only |
| Currency conversion only | Currency MCP only |
| Itinerary plus weather, rain, or current budget conversion | RAG + one or more MCP tools |
| Unsupported destination facts | Clear scope/missing-knowledge response |

## Prompt and context strategy

Stable destination facts must come only from retrieved knowledge-base chunks. Current weather and currency values must come only from MCP results. Responses distinguish source-backed facts from AI recommendations, include source links, preserve relevant user preferences, and explicitly report when retrieved information is insufficient.

Current-turn tool requests are isolated from older conversation messages. For example, after saving a `100000 USD` budget, a new request to `Convert 100 USD to SGD` still converts exactly `100 USD`. A request such as `Convert my budget to SGD and plan the trip` intentionally reuses the saved budget.

## Run the application

### 1. Open the project directory

```bash
cd "/home/nagarro/NAGP_2026/AIML Assignment/AI and ML"
```

### 2. Create and activate a virtual environment

Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure environment variables

```bash
cp .env.example .env
```

For OpenAI embeddings and optional LLM responses, add a valid key with available quota:

```env
OPENAI_API_KEY=your_key_here
MODEL_NAME=gpt-4o-mini
CITY=Singapore
EMBEDDING_MODEL=text-embedding-3-small
EMBEDDING_PROVIDER=openai
```

Never commit `.env`, paste its contents into chat, or put a real key in `.env.example`. The application falls back to deterministic retrieval if OpenAI embeddings are unavailable.

### Configuration reference

| Variable | Required | Default | Purpose |
|---|---:|---|---|
| `OPENAI_API_KEY` | Optional | Empty | Enables OpenAI embeddings and optional LLM responses |
| `MODEL_NAME` | Optional | `gpt-4o-mini` | OpenAI chat model |
| `EMBEDDING_MODEL` | Optional | `text-embedding-3-small` | OpenAI embedding model |
| `EMBEDDING_PROVIDER` | Optional | `openai` | Use `openai` or `local` |
| `LOCAL_EMBEDDING_MODEL` | Optional | `all-MiniLM-L6-v2` | Local Sentence Transformers model |
| `CITY` | Optional | `Singapore` | Default weather city |

### 5. Validate the installation

```bash
python -m py_compile knowledge_base.py mcp_tools.py mcp_server.py travel_agent.py app.py
```

Check MCP discovery:

```bash
printf '%s\n' '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}' '{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}' | python mcp_server.py
```

The tools list should contain `weather_forecast` and `currency_convert`.

### 6. Start Streamlit

```bash
streamlit run app.py
```

Open the URL printed by Streamlit, usually:

```text
http://localhost:8501
```

If that port is busy:

```bash
streamlit run app.py --server.port 8503
```

Then open:

```text
http://127.0.0.1:8503
```

Stop the application with `Ctrl+C` in the terminal running Streamlit.

## UI features

- The assistant displays a `Thinking...` status while retrieval, MCP calls, and response generation are running.
- When generation completes, the status shows the elapsed time, for example `Ready in 2.5s`.
- `Clear conversation` starts a fresh chat session so old messages cannot affect a new demonstration.
- Itinerary responses include a `Download itinerary PDF` button. The PDF contains the rendered itinerary, source-backed facts, MCP weather/currency information, and recommendations.
- Streamlit runs the assistant request synchronously. Therefore a same-session stop button cannot safely interrupt a network or LLM call after it has started. The browser Stop control or terminal `Ctrl+C` can stop the running application; clearing the conversation is available for resetting the chat state.

## Required combined scenario

```text
Create a three-day Singapore itinerary for next week and adjust the activities based on the weather forecast. I enjoy food and cultural experiences and prefer a relaxed plan.
```

Expected response characteristics:

- RAG facts for attractions, neighborhoods, transport, and indoor/outdoor activities
- exact next-week forecast dates from the weather MCP tool
- three day-by-day recommendations
- indoor alternatives when rain probability is high
- source links
- clear separation of facts, MCP information, and recommendations

The number of itinerary days is user-controlled. The weather request uses the same duration, subject to the weather provider's forecast limit.

When both sidebar values and message text are provided, explicit values in the current message take precedence. For example, `Create a 7-day itinerary...` overrides a sidebar default of three days; the sidebar value is used only when the current request does not specify a duration.

## Complete testing scenarios

Run these in the Streamlit chat interface. For each response, check that the information source matches the routing table above.

### A. RAG destination questions

```text
What are the must-visit attractions in Singapore?
```

```text
Which neighbourhoods are suitable for cultural experiences?
```

```text
How can a tourist travel around Singapore?
```

```text
Suggest activities for a family with children.
```

```text
What indoor attractions can I visit?
```

```text
What are the best cultural neighborhoods in Singapore for a first-time traveler?
```

```text
Tell me about Singapore's public transportation and how tourists can use it.
```

Expected: retrieved facts, source links, and an AI recommendation. No current MCP call is needed unless the prompt also asks about current weather or currency.

### B. Weather MCP questions

```text
What is the weather in Singapore?
```

```text
What is the forecast for the next three days?
```

```text
Is rain expected during my trip?
```

```text
Should I plan indoor or outdoor activities tomorrow?
```

Expected: current weather/forecast table, rain probability, MCP provider, and retrieval time. Weather-only responses should not include unrelated `Knowledge-base facts`.

### C. Currency MCP questions

```text
Convert INR 50000 to SGD.
```

```text
How much is 200 SGD in INR?
```

```text
Convert 100 USD to SGD.
```

```text
Convert my currency to SGD.
```

Expected: readable conversion result, exchange rate, MCP provider, and retrieval time. The missing-amount prompt should explain what amount and currencies are required.

### D. Required combined RAG + MCP questions

```text
Create a three-day Singapore itinerary for next week and adjust the activities based on the weather forecast.
```

```text
I have a budget of INR 60000. Convert it to SGD and suggest a three-day itinerary.
```

```text
Suggest outdoor attractions and replace them with indoor options if rain is expected.
```

```text
Plan a family trip and include the latest weather forecast.
```

```text
Create a cultural itinerary and show my budget in the destination currency.
```

```text
Create a 7-day itinerary for next week and adjust it using the weather forecast.
```

Expected: RAG source facts, the relevant current MCP result, a day-by-day plan for the requested duration, and clearly labeled recommendations.

### E. Conversation-memory scenarios

Send each sequence in the same chat session.

Sequence 1:

```text
The length is 7 days and my budget is 100000 USD.
```

```text
Convert 100 USD to SGD.
```

Expected: the second message converts `100 USD`, not the saved `100000 USD`, and does not show old RAG/weather content.

Sequence 2:

```text
The length is 7 days and my budget is 100000 USD.
```

```text
Convert my budget to SGD and plan the trip.
```

Expected: the saved budget is converted and the seven-day itinerary uses the saved trip duration.

Sequence 3:

```text
I am planning a trip to Singapore with my family.
```

```text
We enjoy food and cultural experiences, but we do not like crowded nightlife.
```

```text
Update the itinerary to include weather-safe activities and keep it relaxed.
```

Expected: previous destination, family, food, culture, nightlife, and relaxed-plan preferences are preserved.

### F. Missing knowledge and failure scenarios

```text
What is the capital of France?
```

Expected: a clear information-unavailable response, with no invented answer and no Singapore facts presented as an answer.

```text
Create a 3-day itinerary for Tokyo using the weather forecast.
```

Expected: weather may be retrieved if the provider supports Tokyo, but the assistant must not present Singapore RAG facts as Tokyo facts.

```text
Convert 100 XYZ to SGD.
```

Expected: a clear currency-tool failure message.

```text
Suggest indoor activities for a family with children in Singapore.
```

Expected: RAG knowledge-base response only. The word `indoor` by itself must not trigger the weather MCP tool.

### G. Advanced dynamic-input scenarios

Use the sidebar controls:

- Destination: `Singapore`
- Trip length: `5`
- Budget: `1500`
- Budget currency: `SGD`
- Interests: `food, culture, museums`

Then send:

```text
Plan my trip using the weather forecast.
```

Expected: five day entries, selected interests reflected, current weather used, and indoor alternatives where needed.

You can also send:

```text
destination=Singapore trip_days=5 plan an itinerary using weather
```

Expected: a five-day weather-aware plan.

## Terminal validation

Compile all modules:

```bash
python3 -m py_compile knowledge_base.py mcp_tools.py mcp_server.py travel_agent.py app.py
```

Run the assistant directly:

```bash
python3 -c "from travel_agent import TravelAssistant; print(TravelAssistant().answer('What is the weather forecast in Singapore?'))"
```

The full acceptance suite should verify:

- at least three source documents and chunked retrieval
- RAG source references
- weather MCP
- currency MCP
- combined RAG + MCP itinerary
- multi-turn context
- tool-only routing
- missing-knowledge handling
- MCP failure handling
- dynamic duration and budget behavior

## Troubleshooting

### Port already in use

Start Streamlit on another port:

```bash
streamlit run app.py --server.port 8503
```

### OpenAI quota or authentication error

Confirm that the key is valid and has available quota. The application falls back to deterministic retrieval when embeddings fail. Do not paste the key into the README or commit `.env`.

### Weather or currency provider unavailable

The current MCP section reports the provider failure instead of fabricating a value. Check network access and retry the request.

### Chat response appears slow

The status panel shows elapsed generation time. OpenAI requests and external MCP calls are network-bound. Use `Clear conversation` to reset the session, or stop the Streamlit process with `Ctrl+C`.

### Stale conversation appears in the browser

Click `Clear conversation` in the sidebar or open a new browser session. Streamlit stores chat history in the current session.

## Security and data handling

- Keep `.env` private; it contains credentials.
- Rotate any API key that has been exposed in logs, screenshots, chat, or source control.
- Do not commit API responses containing sensitive user travel information.
- Review Wikivoyage and Visit Singapore reuse terms before redistributing knowledge-base content.
- Weather and currency responses are fetched from external providers when the corresponding tool is called.

## Limitations

- The bundled RAG corpus is Singapore-specific. Other destinations can use weather geocoding, but destination facts are not available unless a matching knowledge base is added.
- The local MCP server uses a JSON-RPC stdio implementation rather than a deployed remote MCP service.
- Streamlit executes an assistant request synchronously; a same-session cancel button cannot safely interrupt an in-flight network or LLM call.
- Forecast availability depends on the external weather provider's date range and network access.

## Development checks

Run these before submitting changes:

```bash
python3 -m py_compile app.py travel_agent.py mcp_tools.py mcp_server.py knowledge_base.py
printf '%s\n' '{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}' | python3 mcp_server.py
```

## Deliverables checklist

- Source code in a Git repository
- Working Streamlit application
- Knowledge-base documents in `data/kb`
- README with architecture, sources, RAG workflow, MCP tools, prompt strategy, setup, and tests
- Sample prompts and expected response characteristics
- Demonstration covering RAG, MCP, combined planning, and conversation memory


