package cc.projectargus.libargus.text;

import java.util.Objects;
import java.util.function.BiConsumer;
import java.util.function.Consumer;

/**
 * Stateful, BPE-boundary-safe finite-state transducer separating reasoning traces
 * (e.g. {@code <think>...</think>}, {@code <|thought|>...<|/thought|>}, or
 * {@code <|channel>thought...<channel|>}) from visible assistant text across arbitrary
 * multi-piece token boundaries.
 *
 * <p>Guarantees that partial tag prefixes (e.g. {@code "<thi"} or {@code "</thi"}) are held back
 * until confirmed or refuted, preventing tag fragments from ever leaking into streaming callbacks,
 * while flushing any unclosed reasoning suffix cleanly upon stream completion.
 *
 * <p>Once the parser enters the visible response state, it latches in that state for the remainder
 * of the turn so prose quoting the open tag (e.g. explaining {@code "<think>"} in Markdown) cannot
 * hijack visible output. Call {@link #reset(boolean)} to reuse the parser across turns.
 */
public final class ArgusThinkingParser {

    public static final String DEFAULT_OPEN_TAG = "<think>";
    public static final String DEFAULT_CLOSE_TAG = "</think>";
    private static final int MAX_LEADING_WHITESPACE = 32;

    private static final int STATE_DETECT_OPEN = 0;
    private static final int STATE_STRIP_POST_OPEN_NEWLINE = 1;
    private static final int STATE_IN_THINKING = 2;
    private static final int STATE_STRIP_POST_CLOSE_NEWLINE = 3;
    private static final int STATE_IN_RESPONSE = 4;

    /**
     * Completed parsed output separating visible assistant text and optional reasoning trace.
     *
     * @param text     visible response text (never {@code null})
     * @param thinking extracted reasoning text, or {@code null} if no thinking block was entered
     */
    public record ParsedOutput(String text, String thinking) {}

    private final String openTag;
    private final String closeTag;
    private final Consumer<String> onResponse;
    private final Consumer<String> onThinking;
    private final StringBuilder pending;
    private final StringBuilder fullThinking;
    private final StringBuilder fullResponse;
    private int state;
    private boolean sawThinking;
    private boolean sawCarriageReturnAfterOpen;

    /**
     * Creates a parser using the default {@code <think>} / {@code </think>} tags with full-output accumulation.
     *
     * @param promptEndsWithOpenTag true if the formatted prompt already ends with {@code <think>}
     * @param chunkSink             optional streaming callback receiving {@code (chunk, isThinking)}
     */
    public ArgusThinkingParser(boolean promptEndsWithOpenTag, BiConsumer<String, Boolean> chunkSink) {
        this(DEFAULT_OPEN_TAG, DEFAULT_CLOSE_TAG, promptEndsWithOpenTag, chunkSink);
    }

    /**
     * Creates a parser using the default {@code <think>} / {@code </think>} tags with separate response
     * and thinking consumers and full-output accumulation.
     *
     * @param promptEndsWithOpenTag true if the formatted prompt already ends with {@code <think>}
     * @param onResponse            optional streaming callback receiving visible response chunks
     * @param onThinking            optional streaming callback receiving reasoning trace chunks
     */
    public ArgusThinkingParser(
        boolean promptEndsWithOpenTag,
        Consumer<String> onResponse,
        Consumer<String> onThinking
    ) {
        this(DEFAULT_OPEN_TAG, DEFAULT_CLOSE_TAG, promptEndsWithOpenTag, true, onResponse, onThinking);
    }

    /**
     * Creates a parser with custom open/close reasoning tags and full-output accumulation.
     *
     * @param openTag               opening reasoning delimiter (non-empty, must not start with whitespace)
     * @param closeTag              closing reasoning delimiter (non-empty)
     * @param promptEndsWithOpenTag true if the formatted prompt already ends with {@code openTag}
     * @param chunkSink             optional streaming callback receiving {@code (chunk, isThinking)}
     */
    public ArgusThinkingParser(
        String openTag,
        String closeTag,
        boolean promptEndsWithOpenTag,
        BiConsumer<String, Boolean> chunkSink
    ) {
        this(
            openTag,
            closeTag,
            promptEndsWithOpenTag,
            true,
            chunkSink != null ? chunk -> chunkSink.accept(chunk, Boolean.FALSE) : null,
            chunkSink != null ? chunk -> chunkSink.accept(chunk, Boolean.TRUE) : null
        );
    }

    /**
     * Creates a parser with custom open/close reasoning tags and separate response/thinking callbacks.
     *
     * @param openTag               opening reasoning delimiter (non-empty, must not start with whitespace)
     * @param closeTag              closing reasoning delimiter (non-empty)
     * @param promptEndsWithOpenTag true if the formatted prompt already ends with {@code openTag}
     * @param onResponse            optional streaming callback receiving visible response chunks
     * @param onThinking            optional streaming callback receiving reasoning trace chunks
     */
    public ArgusThinkingParser(
        String openTag,
        String closeTag,
        boolean promptEndsWithOpenTag,
        Consumer<String> onResponse,
        Consumer<String> onThinking
    ) {
        this(openTag, closeTag, promptEndsWithOpenTag, true, onResponse, onThinking);
    }

    /**
     * Full constructor supporting custom reasoning delimiters, optional O(tag-length) non-accumulating
     * streaming mode, and dedicated response/thinking callbacks.
     *
     * @param openTag               opening reasoning delimiter (non-empty, must not start with whitespace)
     * @param closeTag              closing reasoning delimiter (non-empty)
     * @param promptEndsWithOpenTag true if the formatted prompt already ends with {@code openTag}
     * @param accumulateFullOutput  if {@code true}, accumulates full text/thinking for {@link #finish()};
     *                              if {@code false}, streams chunks with O(tag-length) memory overhead
     * @param onResponse            optional streaming callback receiving visible response chunks
     * @param onThinking            optional streaming callback receiving reasoning trace chunks
     */
    public ArgusThinkingParser(
        String openTag,
        String closeTag,
        boolean promptEndsWithOpenTag,
        boolean accumulateFullOutput,
        Consumer<String> onResponse,
        Consumer<String> onThinking
    ) {
        validateTag(openTag, "openTag", true);
        validateTag(closeTag, "closeTag", false);
        this.openTag = openTag;
        this.closeTag = closeTag;
        this.onResponse = onResponse;
        this.onThinking = onThinking;
        this.pending = new StringBuilder(Math.max(32, Math.max(openTag.length(), closeTag.length()) + 16));
        this.fullThinking = accumulateFullOutput ? new StringBuilder() : null;
        this.fullResponse = accumulateFullOutput ? new StringBuilder() : null;
        initState(promptEndsWithOpenTag);
    }

    public String openTag() {
        return openTag;
    }

    public String closeTag() {
        return closeTag;
    }

    /**
     * Returns {@code true} if {@code formattedPrompt} ends with {@link #DEFAULT_OPEN_TAG}
     * (ignoring trailing whitespace).
     */
    public static boolean promptEndsWithOpenTag(String formattedPrompt) {
        return promptEndsWithOpenTag(formattedPrompt, DEFAULT_OPEN_TAG);
    }

    /**
     * Returns {@code true} if {@code formattedPrompt} ends with {@code openTag}
     * (ignoring trailing whitespace).
     */
    public static boolean promptEndsWithOpenTag(String formattedPrompt, String openTag) {
        validateTag(openTag, "openTag", true);
        if (formattedPrompt == null || formattedPrompt.isEmpty()) {
            return false;
        }
        int end = formattedPrompt.length();
        while (end > 0 && Character.isWhitespace(formattedPrompt.charAt(end - 1))) {
            end--;
        }
        return end >= openTag.length()
            && formattedPrompt.regionMatches(end - openTag.length(), openTag, 0, openTag.length());
    }

    /**
     * Parses a complete generated string using default {@code <think>} / {@code </think>} tags.
     */
    public static ParsedOutput parseComplete(String rawText, boolean promptEndsWithOpenTag) {
        return parseComplete(rawText, DEFAULT_OPEN_TAG, DEFAULT_CLOSE_TAG, promptEndsWithOpenTag);
    }

    /**
     * Parses a complete generated string using custom {@code openTag} / {@code closeTag} delimiters.
     */
    public static ParsedOutput parseComplete(
        String rawText,
        String openTag,
        String closeTag,
        boolean promptEndsWithOpenTag
    ) {
        ArgusThinkingParser parser = new ArgusThinkingParser(
            openTag,
            closeTag,
            promptEndsWithOpenTag,
            true,
            null,
            null
        );
        if (rawText != null && !rawText.isEmpty()) {
            parser.accept(rawText);
        }
        return parser.finish();
    }

    /**
     * Feeds the next decoded UTF-8 piece into the transducer, emitting any unambiguous
     * thinking or response chunks immediately.
     */
    public void accept(String piece) {
        if (piece == null || piece.isEmpty()) {
            return;
        }
        if (state == STATE_IN_RESPONSE) {
            emitResponse(piece);
            return;
        }
        pending.append(piece);
        drainPending();
    }

    /**
     * Flushes any held-back partial prefix or unclosed reasoning suffix at end-of-stream and
     * returns the parsed output.
     *
     * <p>When constructed with {@code accumulateFullOutput = false}, returns
     * {@code new ParsedOutput("", sawThinking ? "" : null)} after flushing remaining chunks to callbacks.
     */
    public ParsedOutput finish() {
        if (pending.length() > 0) {
            if (state == STATE_DETECT_OPEN || state == STATE_IN_RESPONSE) {
                emitResponse(pending.toString());
            } else if (state == STATE_IN_THINKING) {
                emitThinking(pending.toString());
            }
            pending.setLength(0);
        }
        if (fullResponse == null) {
            return new ParsedOutput("", sawThinking ? "" : null);
        }
        String thinkingOut = sawThinking ? fullThinking.toString() : null;
        return new ParsedOutput(fullResponse.toString(), thinkingOut);
    }

    /**
     * Resets the parser state and clears internal buffers for reuse on a subsequent turn.
     */
    public void reset(boolean promptEndsWithOpenTag) {
        pending.setLength(0);
        if (fullThinking != null) {
            fullThinking.setLength(0);
        }
        if (fullResponse != null) {
            fullResponse.setLength(0);
        }
        initState(promptEndsWithOpenTag);
    }

    private void initState(boolean promptEndsWithOpenTag) {
        this.sawCarriageReturnAfterOpen = false;
        if (promptEndsWithOpenTag) {
            this.state = STATE_STRIP_POST_OPEN_NEWLINE;
            this.sawThinking = true;
        } else {
            this.state = STATE_DETECT_OPEN;
            this.sawThinking = false;
        }
    }

    private void drainPending() {
        boolean progress = true;
        while (progress && pending.length() > 0) {
            progress = false;
            switch (state) {
                case STATE_DETECT_OPEN -> {
                    int wsLen = countLeadingWhitespace(pending);
                    if (wsLen == pending.length()) {
                        if (wsLen > MAX_LEADING_WHITESPACE) {
                            String flushed = pending.toString();
                            pending.setLength(0);
                            state = STATE_IN_RESPONSE;
                            emitResponse(flushed);
                        }
                        return;
                    }
                    int remLen = pending.length() - wsLen;
                    int cmpLen = Math.min(remLen, openTag.length());
                    if (!regionMatches(pending, wsLen, openTag, cmpLen)) {
                        String flushed = pending.toString();
                        pending.setLength(0);
                        state = STATE_IN_RESPONSE;
                        emitResponse(flushed);
                        return;
                    }
                    if (remLen >= openTag.length()) {
                        pending.delete(0, wsLen + openTag.length());
                        sawThinking = true;
                        state = STATE_STRIP_POST_OPEN_NEWLINE;
                        progress = true;
                    }
                }
                case STATE_STRIP_POST_OPEN_NEWLINE -> {
                    char c0 = pending.charAt(0);
                    if (!sawCarriageReturnAfterOpen && c0 == '\r') {
                        pending.deleteCharAt(0);
                        sawCarriageReturnAfterOpen = true;
                        progress = true;
                    } else if (c0 == '\n') {
                        pending.deleteCharAt(0);
                        state = STATE_IN_THINKING;
                        progress = true;
                    } else {
                        state = STATE_IN_THINKING;
                        progress = true;
                    }
                }
                case STATE_IN_THINKING -> {
                    int closeIdx = pending.indexOf(closeTag);
                    if (closeIdx >= 0) {
                        if (closeIdx > 0) {
                            emitThinking(pending.substring(0, closeIdx));
                        }
                        pending.delete(0, closeIdx + closeTag.length());
                        state = STATE_STRIP_POST_CLOSE_NEWLINE;
                        progress = true;
                    } else {
                        int holdback = longestSuffixMatchingPrefix(pending, closeTag);
                        int safeLen = pending.length() - holdback;
                        if (safeLen > 0) {
                            emitThinking(pending.substring(0, safeLen));
                            pending.delete(0, safeLen);
                        }
                    }
                }
                case STATE_STRIP_POST_CLOSE_NEWLINE -> {
                    int strip = 0;
                    while (strip < pending.length()) {
                        char ch = pending.charAt(strip);
                        if (ch == '\r' || ch == '\n') {
                            strip++;
                        } else {
                            break;
                        }
                    }
                    if (strip > 0) {
                        pending.delete(0, strip);
                    }
                    if (pending.length() > 0) {
                        String rest = pending.toString();
                        pending.setLength(0);
                        state = STATE_IN_RESPONSE;
                        emitResponse(rest);
                    }
                }
                case STATE_IN_RESPONSE -> {
                    String rest = pending.toString();
                    pending.setLength(0);
                    emitResponse(rest);
                }
                default -> throw new IllegalStateException("Unknown parser state: " + state);
            }
        }
    }

    private void emitThinking(String chunk) {
        if (chunk.isEmpty()) {
            return;
        }
        if (fullThinking != null) {
            fullThinking.append(chunk);
        }
        if (onThinking != null) {
            onThinking.accept(chunk);
        }
    }

    private void emitResponse(String chunk) {
        if (chunk.isEmpty()) {
            return;
        }
        if (fullResponse != null) {
            fullResponse.append(chunk);
        }
        if (onResponse != null) {
            onResponse.accept(chunk);
        }
    }

    private static void validateTag(String tag, String paramName, boolean rejectLeadingWhitespace) {
        Objects.requireNonNull(tag, paramName);
        if (tag.isEmpty()) {
            throw new IllegalArgumentException(paramName + " must not be empty");
        }
        if (rejectLeadingWhitespace && Character.isWhitespace(tag.charAt(0))) {
            throw new IllegalArgumentException(paramName + " must not start with whitespace");
        }
    }

    private static int countLeadingWhitespace(StringBuilder sb) {
        int i = 0;
        int len = sb.length();
        while (i < len && Character.isWhitespace(sb.charAt(i))) {
            i++;
        }
        return i;
    }

    private static boolean regionMatches(StringBuilder sb, int sbOffset, String target, int length) {
        for (int i = 0; i < length; i++) {
            if (sb.charAt(sbOffset + i) != target.charAt(i)) {
                return false;
            }
        }
        return true;
    }

    private static int longestSuffixMatchingPrefix(StringBuilder sb, String tag) {
        int maxCheck = Math.min(sb.length(), tag.length() - 1);
        for (int len = maxCheck; len >= 1; len--) {
            if (regionMatches(sb, sb.length() - len, tag, len)) {
                return len;
            }
        }
        return 0;
    }
}
