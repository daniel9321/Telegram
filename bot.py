import os
import io
import logging
import subprocess
import tempfile
from pathlib import Path
from datetime import datetime

import anthropic
import requests
from telegram import Update
from telegram.ext import ApplicationBuilder, CommandHandler, MessageHandler, ContextTypes, filters

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

TELEGRAM_BOT_TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
SCREENSHOTS_DIR = Path(os.environ.get("SCREENSHOTS_DIR", "screenshots"))
SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)

anthropic_client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY) if ANTHROPIC_API_KEY else None

# Tools available to Claude
TOOLS = [
    {
        "name": "take_screenshot",
        "description": "Take a screenshot of the current screen and send it directly to the Telegram chat. The image will be sent immediately after being captured.",
        "input_schema": {
            "type": "object",
            "properties": {
                "caption": {
                    "type": "string",
                    "description": "Optional caption to include with the screenshot",
                }
            },
            "required": [],
        },
    }
]


def take_screenshot() -> Path:
    """Take a screenshot and save it to disk. Returns the path."""
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    screenshot_path = SCREENSHOTS_DIR / f"screen-{timestamp}.png"

    # Try scrot first (Linux), then fallback to other methods
    try:
        subprocess.run(["scrot", str(screenshot_path)], check=True, timeout=10)
        logger.info(f"Screenshot saved via scrot: {screenshot_path}")
        return screenshot_path
    except (subprocess.CalledProcessError, FileNotFoundError):
        pass

    # Try gnome-screenshot
    try:
        subprocess.run(
            ["gnome-screenshot", "-f", str(screenshot_path)], check=True, timeout=10
        )
        logger.info(f"Screenshot saved via gnome-screenshot: {screenshot_path}")
        return screenshot_path
    except (subprocess.CalledProcessError, FileNotFoundError):
        pass

    # Try import (ImageMagick)
    try:
        subprocess.run(
            ["import", "-window", "root", str(screenshot_path)], check=True, timeout=10
        )
        logger.info(f"Screenshot saved via ImageMagick: {screenshot_path}")
        return screenshot_path
    except (subprocess.CalledProcessError, FileNotFoundError):
        pass

    # Fallback: use mss or PIL
    try:
        import mss
        import mss.tools

        with mss.mss() as sct:
            monitor = sct.monitors[0]
            sct_img = sct.grab(monitor)
            mss.tools.to_png(sct_img.rgb, sct_img.size, output=str(screenshot_path))
        logger.info(f"Screenshot saved via mss: {screenshot_path}")
        return screenshot_path
    except ImportError:
        pass

    raise RuntimeError(
        "No screenshot tool available. Install scrot, gnome-screenshot, ImageMagick, or mss."
    )


async def send_photo_to_chat(
    bot, chat_id: int, photo_path: Path, caption: str = None
) -> None:
    """Send a photo file to a Telegram chat."""
    with open(photo_path, "rb") as photo_file:
        await bot.send_photo(
            chat_id=chat_id,
            photo=photo_file,
            caption=caption,
        )
    logger.info(f"Photo sent to chat {chat_id}: {photo_path}")


async def process_tool_call(
    tool_name: str, tool_input: dict, bot, chat_id: int
) -> str:
    """Execute a tool call and return the result string."""
    if tool_name == "take_screenshot":
        caption = tool_input.get("caption")
        try:
            screenshot_path = take_screenshot()
            await send_photo_to_chat(bot, chat_id, screenshot_path, caption=caption)
            return f"Screenshot taken and sent successfully. Saved at: {screenshot_path}"
        except Exception as e:
            logger.error(f"Screenshot failed: {e}")
            return f"Failed to take/send screenshot: {e}"
    return f"Unknown tool: {tool_name}"


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle incoming text messages using Claude with tool use."""
    user_message = update.message.text
    chat_id = update.effective_chat.id
    bot = context.bot

    if not anthropic_client:
        await update.message.reply_text(
            "ANTHROPIC_API_KEY is not configured. Please set it in your environment."
        )
        return

    messages = [{"role": "user", "content": user_message}]

    # Agentic loop: keep running until Claude stops requesting tool calls
    while True:
        response = anthropic_client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=1024,
            system=(
                "Bạn là TroLy, một trợ lý thông minh trên Telegram. "
                "Bạn có thể chụp ảnh màn hình và gửi trực tiếp vào chat này bằng tool take_screenshot. "
                "Khi người dùng yêu cầu chụp ảnh màn hình, hãy sử dụng tool đó ngay lập tức — "
                "ảnh sẽ được gửi trực tiếp vào chat mà không cần bước trung gian nào."
            ),
            tools=TOOLS,
            messages=messages,
        )

        # Collect any text content to send
        text_parts = []
        tool_uses = []

        for block in response.content:
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "tool_use":
                tool_uses.append(block)

        # Send text reply if any
        if text_parts:
            await update.message.reply_text("\n".join(text_parts))

        # If Claude wants to stop (no tool calls), we're done
        if response.stop_reason == "end_turn" or not tool_uses:
            break

        # Execute tool calls and build tool_results for next iteration
        tool_results = []
        for tool_use in tool_uses:
            result = await process_tool_call(
                tool_use.name, tool_use.input, bot, chat_id
            )
            tool_results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": tool_use.id,
                    "content": result,
                }
            )

        # Append assistant turn and tool results to messages
        messages.append({"role": "assistant", "content": response.content})
        messages.append({"role": "user", "content": tool_results})


async def cmd_screenshot(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /screenshot command directly (without going through Claude)."""
    chat_id = update.effective_chat.id
    bot = context.bot
    caption = " ".join(context.args) if context.args else None

    await update.message.reply_text("Đang chụp ảnh màn hình...")
    try:
        screenshot_path = take_screenshot()
        await send_photo_to_chat(bot, chat_id, screenshot_path, caption=caption)
    except Exception as e:
        await update.message.reply_text(f"Lỗi khi chụp ảnh: {e}")


async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "Xin chào! Tôi là TroLy. Tôi có thể:\n"
        "• Trả lời câu hỏi của bạn\n"
        "• Chụp ảnh màn hình và gửi trực tiếp vào chat (/screenshot)\n\n"
        "Hãy nhắn tin cho tôi!"
    )


def main() -> None:
    app = ApplicationBuilder().token(TELEGRAM_BOT_TOKEN).build()

    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("screenshot", cmd_screenshot))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    logger.info("Bot is running...")
    app.run_polling()


if __name__ == "__main__":
    main()
