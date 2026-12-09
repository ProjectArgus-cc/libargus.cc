package cc.projectargus.libargus.text;

import static org.junit.jupiter.api.Assertions.*;

import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.Test;

/**
 * Fanged unit tests for {@link ArgusThinkingParser} verifying arbitrary BPE token boundaries,
 * custom reasoning delimiters (Gemma 4 / Harmony / Qwen / DeepSeek), self-overlapping tag holdback,
 * prose tag-injection immunity, non-accumulating streaming mode, and multi-turn reset.
 */
class ArgusThinkingParserTest {

    @Test
    void testCharByCharStreamingAndSelfOverlappingCloseHoldback() {
        String raw = "  <think>\r\nFirst </thi</think>\r\nFinal answer with literal <think> tag.";
        StringBuilder streamedThink = new StringBuilder();
        StringBuilder streamedText = new StringBuilder();

        ArgusThinkingParser parser = new ArgusThinkingParser(false, (chunk, isThinking) -> {
            assertFalse(chunk.contains("</think>"), "Close tag leaked into streaming callback: " + chunk);
            if (isThinking) {
                streamedThink.append(chunk);
            } else {
                streamedText.append(chunk);
            }
        });

        for (int i = 0; i < raw.length(); i++) {
            parser.accept(String.valueOf(raw.charAt(i)));
        }
        ArgusThinkingParser.ParsedOutput result = parser.finish();

        assertEquals("First </thi", result.thinking());
        assertEquals("Final answer with literal <think> tag.", result.text());
        assertEquals(result.thinking(), streamedThink.toString());
        assertEquals(result.text(), streamedText.toString());
    }

    @Test
    void testCustomTagsForGemmaAndChannelReasoningModels() {
        String gemmaRaw = "<|thought|>\nCompute 2+2=4<|/thought|>\n\n4";
        ArgusThinkingParser.ParsedOutput gemma = ArgusThinkingParser.parseComplete(
            gemmaRaw, "<|thought|>", "<|/thought|>", false
        );
        assertEquals("Compute 2+2=4", gemma.thinking());
        assertEquals("4", gemma.text());

        String channelRaw = "<|channel>thought\nStep A -> Step B<channel|>\nDone";
        ArgusThinkingParser.ParsedOutput channel = ArgusThinkingParser.parseComplete(
            channelRaw, "<|channel>thought", "<channel|>", false
        );
        assertEquals("Step A -> Step B", channel.thinking());
        assertEquals("Done", channel.text());

        assertTrue(ArgusThinkingParser.promptEndsWithOpenTag("<|im_start|>assistant\n<|thought|>  \n", "<|thought|>"));
        assertFalse(ArgusThinkingParser.promptEndsWithOpenTag("<|im_start|>assistant\n", "<|thought|>"));
    }

    @Test
    void testNonAccumulatingStreamingModeAndDualConsumers() {
        List<String> thinkingChunks = new ArrayList<>();
        List<String> responseChunks = new ArrayList<>();

        ArgusThinkingParser parser = new ArgusThinkingParser(
            "<think>",
            "</think>",
            true,
            false,
            responseChunks::add,
            thinkingChunks::add
        );
        parser.accept("\nPart 1 ");
        parser.accept("Part 2</th");
        parser.accept("ink>\nVisible reply");
        ArgusThinkingParser.ParsedOutput out = parser.finish();

        assertEquals("Part 1 Part 2", String.join("", thinkingChunks));
        assertEquals("Visible reply", String.join("", responseChunks));
        // Non-accumulating mode does not retain full buffers in memory
        assertEquals("", out.text());
        assertEquals("", out.thinking());
    }

    @Test
    void testResetReusesParserCleanlyAcrossTurns() {
        StringBuilder think = new StringBuilder();
        StringBuilder text = new StringBuilder();
        ArgusThinkingParser parser = new ArgusThinkingParser(false, text::append, think::append);

        parser.accept("<think>\nTurn1Think</think>\nTurn1Reply");
        ArgusThinkingParser.ParsedOutput turn1 = parser.finish();
        assertEquals("Turn1Think", turn1.thinking());
        assertEquals("Turn1Reply", turn1.text());

        think.setLength(0);
        text.setLength(0);
        parser.reset(true);
        parser.accept("Turn2UnclosedThink");
        ArgusThinkingParser.ParsedOutput turn2 = parser.finish();
        assertEquals("Turn2UnclosedThink", turn2.thinking());
        assertEquals("", turn2.text());

        think.setLength(0);
        text.setLength(0);
        parser.reset(false);
        parser.accept("Plain response without reasoning");
        ArgusThinkingParser.ParsedOutput turn3 = parser.finish();
        assertNull(turn3.thinking());
        assertEquals("Plain response without reasoning", turn3.text());
    }

    @Test
    void testTagValidationRejectsInvalidDelimiters() {
        assertThrows(NullPointerException.class, () -> new ArgusThinkingParser(null, "</think>", false, null));
        assertThrows(IllegalArgumentException.class, () -> new ArgusThinkingParser("", "</think>", false, null));
        assertThrows(IllegalArgumentException.class, () -> new ArgusThinkingParser(" <think>", "</think>", false, null));
        assertThrows(IllegalArgumentException.class, () -> new ArgusThinkingParser("<think>", "", false, null));
    }
}
