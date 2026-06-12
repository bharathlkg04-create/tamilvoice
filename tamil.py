import time
import asyncio
import base64
import os
import io
import httpx
from dotenv import load_dotenv
from sarvamai import SarvamAI
from livekit import agents, rtc
from livekit.agents import Agent, AgentSession, tts as lk_tts, stt as lk_stt
from livekit.agents.tts.tts import AudioEmitter
from livekit.agents import function_tool, RunContext
from livekit.plugins import openai, silero
from livekit.agents import RoomInputOptions
load_dotenv()

sarvam = SarvamAI(api_subscription_key=os.getenv("SARVAM_API_KEY"))


# ── SerpAPI web search ─────────────────────────────────────────────
async def fetch_search(query: str) -> str:
    async with httpx.AsyncClient(timeout=10) as client:
        response = await client.get(
            "https://serpapi.com/search",
            params={
                "q": query,
                "api_key": os.getenv("SERPAPI_KEY"),
                "num": 3,
            },
        )
        data = response.json()
        results = data.get("organic_results", [])
        if not results:
            return "No results found."
        parts = []
        for r in results[:3]:
            title = r.get("title", "")
            snippet = r.get("snippet", "")
            parts.append(f"{title}. {snippet}")
        return " ".join(parts)


# ── Tamil Agent class with tool ────────────────────────────────────
class TamilAgent(Agent):
    def __init__(self):
        super().__init__(
            instructions="""
            You are a helpful Tamil AI assistant.
            Always respond in Tamil language.
            Answer clearly and briefly in under 2 sentences.
            Never use lists or bullet points.
            When the user asks about news, current events, scores,
            weather, or anything requiring latest information,
            always call the search_web tool first before answering.
            Never say you don't know — always search first.
            """
        )

    @function_tool
    async def search_web(self, context: RunContext, query: str) -> str:
        """
        Search the web for latest news, current events, scores, updates,
        or any real-time information. Always call this when user asks
        about recent or current topics.
        """
        print(f"\n[SEARCH] Querying SerpAPI: {query}")
        result = await fetch_search(query)
        print(f"[SEARCH RESULT] {result[:200]}")
        return result


# ── Custom Sarvam TTS ──────────────────────────────────────────────
class SarvamTTS(lk_tts.TTS):
    def __init__(self):
        super().__init__(
            capabilities=lk_tts.TTSCapabilities(streaming=False),
            sample_rate=22050,
            num_channels=1,
        )

    def synthesize(self, text: str, **kwargs) -> lk_tts.ChunkedStream:
        return SarvamTTSStream(
            tts=self,
            input_text=text,
            conn_options=kwargs.get("conn_options"),
        )


class SarvamTTSStream(lk_tts.ChunkedStream):
    def __init__(self, *, tts: SarvamTTS, input_text: str, conn_options=None):
        if conn_options is None:
            from livekit.agents import APIConnectOptions
            conn_options = APIConnectOptions()
        super().__init__(tts=tts, input_text=input_text, conn_options=conn_options)

    async def _run(self, output_emitter: AudioEmitter) -> None:
        loop = asyncio.get_event_loop()
        response = await loop.run_in_executor(
            None,
            lambda: sarvam.text_to_speech.convert(
                model="bulbul:v3",
                text=self.input_text,
                target_language_code="ta-IN",
                speaker="shubh",
            ),
        )
        audio_bytes = base64.b64decode(response.audios[0])
        output_emitter.initialize(
            request_id="sarvam-tts",
            sample_rate=22050,
            num_channels=1,
            mime_type="audio/wav",
        )
        output_emitter.push(audio_bytes)


# ── Custom Sarvam STT ──────────────────────────────────────────────
class SarvamSTT(lk_stt.STT):
    def __init__(self):
        super().__init__(capabilities=lk_stt.STTCapabilities(
            streaming=False, interim_results=False
        ))

    async def _recognize_impl(self, buffer, *, language=None, conn_options=None):
        if isinstance(buffer, list):
            combined = rtc.combine_audio_frames(buffer)
        else:
            combined = buffer
        wav_bytes = combined.to_wav_bytes()
        loop = asyncio.get_event_loop()
        response = await loop.run_in_executor(
            None,
            lambda: sarvam.speech_to_text.transcribe(
                file=io.BytesIO(wav_bytes),
                model="saaras:v3",
                mode="transcribe",
            ),
        )
        return lk_stt.SpeechEvent(
            type=lk_stt.SpeechEventType.FINAL_TRANSCRIPT,
            alternatives=[lk_stt.SpeechData(
                text=response.transcript,
                language="ta-IN",
                confidence=1.0,
            )],
        )


# ── Entrypoint ─────────────────────────────────────────────────────
async def entrypoint(ctx: agents.JobContext):
    await ctx.connect()

    session = AgentSession(
        stt=SarvamSTT(),
        llm=openai.LLM(model="gpt-4o-mini"),
        tts=SarvamTTS(),
        vad=silero.VAD.load(
            min_silence_duration=0.3,
            min_speech_duration=0.05,
        ),
    )

    await session.start(
        room=ctx.room,
        agent=TamilAgent(),
           room_input_options=RoomInputOptions(close_on_disconnect=False),   # tool is inside the agent class
    )

    @session.on("user_speech_committed")
    def on_user_speech(event):
        event._start_time = time.perf_counter()
        print(f"\n[USER] {event.transcript}")

    @session.on("agent_speech_committed")
    def on_agent_reply(event):
        start = getattr(event, "_start_time", None)
        if start:
            elapsed = time.perf_counter() - start
            print(f"[AGENT] {event.transcript}")
            print(f"[LATENCY] {elapsed:.2f}s")

    await session.generate_reply(
        instructions="Greet the user warmly in Tamil in one short sentence."
    )


if __name__ == "__main__":
    agents.cli.run_app(
        agents.WorkerOptions(entrypoint_fnc=entrypoint),
    )