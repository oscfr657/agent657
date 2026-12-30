from ollama import chat

from utils import (
    AGENT_MAX_HISTORY,
    AGENT_MAX_STEPS,
    HARDWARE_PROFILE,
    OLLAMA_MODEL,
    OLLAMA_NUM_CTX,
    WORK_DIR,
    list_media_and_json_files,
    list_workspace_files,
    read_json_file,
    read_text_file,
)

from skill_tools import load_skill

from video_agent_tools import (
    concat_clips_ffmpeg,
    transcribe_audio_to_text,
    upscale_video_realesrgan_1080p,
)
from video_create_tools import (
    generate_video_with_wan,
    generate_video_with_wan_from_image,
    improve_prompt_with_ollama,
)

from gif_tools import (
    concat_gifs,
    create_gif_from_images,
    create_gif_from_image_description,
)

from wikipedia_tools import (
    answer_from_wikipedia,
    read_wikipedia_article,
    search_wikipedia,
)

from calendar_tools import (
    read_ics_events,
    summarize_ics_next_week,
)

TOOLS = {
    "load_skill": load_skill,
    "list_workspace_files": list_workspace_files,
    "read_text_file": read_text_file,
    "list_media_and_json_files": list_media_and_json_files,
    "read_json_file": read_json_file,
    "search_wikipedia": search_wikipedia,
    "read_wikipedia_article": read_wikipedia_article,
    "answer_from_wikipedia": answer_from_wikipedia,
    "read_ics_events": read_ics_events,
    "summarize_ics_next_week": summarize_ics_next_week,
    "transcribe_audio_to_text": transcribe_audio_to_text,
    "concat_clips_ffmpeg": concat_clips_ffmpeg,
    "upscale_video_realesrgan_1080p": upscale_video_realesrgan_1080p,
    "improve_prompt_with_ollama": improve_prompt_with_ollama,
    "generate_video_with_wan": generate_video_with_wan,
    "generate_video_with_wan_from_image": generate_video_with_wan_from_image,
    "create_gif_from_images": create_gif_from_images,
    "create_gif_from_image_description": create_gif_from_image_description,
    "concat_gifs": concat_gifs,
}


def trim_history(messages: list, max_messages: int = AGENT_MAX_HISTORY) -> list:
    """Keeps the system prompt and the most recent messages to keep RAM and context usage low."""
    if len(messages) <= max_messages:
        return messages
    system_msg = messages[0]
    recent = messages[-(max_messages - 1) :]
    # Avoid starting in the middle of a 'tool' message without a preceding assistant tool_call
    while recent and getattr(recent[0], "role", None) == "tool":
        recent = recent[1:]
    return [system_msg] + recent


def run_turn(
    messages: list,
    model: str = OLLAMA_MODEL,
    max_steps: int = AGENT_MAX_STEPS,
) -> str:
    for _ in range(max_steps):
        response = chat(
            model=model,
            messages=trim_history(messages),
            tools=list(TOOLS.values()),
            options={"num_ctx": OLLAMA_NUM_CTX},
        )
        messages.append(response.message)
        if not response.message.tool_calls:
            return response.message.content or ""
        for call in response.message.tool_calls:
            fn_name = call.function.name
            args = call.function.arguments or {}
            fn = TOOLS.get(fn_name)
            if fn is None:
                result = f"Unknown tool: {fn_name}"
            else:
                try:
                    result = str(fn(**args))
                except Exception as exc:
                    result = f"Tool error ({fn_name}): {exc}"
            messages.append(
                {
                    "role": "tool",
                    "tool_name": fn_name,
                    "content": result,
                }
            )
    return "The agent reached the maximum number of steps without completing."


def interactive_session(model: str = OLLAMA_MODEL) -> None:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    system_prompt = (
        f"You are a local AI agent running on a {HARDWARE_PROFILE} profile and working in the folder {WORK_DIR}. "
        "Remember what has been done earlier in the session, "
        "use the available tools when needed. "
        "Call only one tool at a time and briefly report what happened."
    )
    messages = [{"role": "system", "content": system_prompt}]
    print(f"Interactive agent started ({model}, profile={HARDWARE_PROFILE}, ctx={OLLAMA_NUM_CTX}).")
    print(f"Working directory: {WORK_DIR}")
    print("Enter a command, 'clear' for a new session, or 'exit' to quit.\n")
    while True:
        try:
            user_input = input("You > ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting session.")
            break
        if not user_input:
            continue
        cmd = user_input.lower()
        if cmd in {"exit", "quit"}:
            print("Exiting session.")
            break
        if cmd == "clear":
            messages = [{"role": "system", "content": system_prompt}]
            print("Conversation history cleared.\n")
            continue
        messages.append({"role": "user", "content": user_input})
        try:
            reply = run_turn(messages, model=model)
            print(f"\nAgent > {reply}\n")
        except Exception as exc:
            print(f"\nError during execution: {exc}\n")


if __name__ == "__main__":
    interactive_session()