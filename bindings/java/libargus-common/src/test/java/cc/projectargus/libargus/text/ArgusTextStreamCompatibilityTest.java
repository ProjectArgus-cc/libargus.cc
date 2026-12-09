package cc.projectargus.libargus.text;

import static org.junit.jupiter.api.Assertions.*;

import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.Test;

/**
 * Verifies exact behavioral equivalence between the public {@code cc.projectargus.libargus.text}
 * streaming classes and their {@code @Deprecated} {@code cc.projectargus.libargus.internal} shims.
 */
@SuppressWarnings("removal")
class ArgusTextStreamCompatibilityTest {

    @Test
    void testUtf8DecoderPublicAndDeprecatedShimEquivalence() {
        String sample = "Hello 🌍 日本語 🚀!";
        byte[] utf8 = sample.getBytes(StandardCharsets.UTF_8);

        ArgusUtf8StreamDecoder publicDecoder = new ArgusUtf8StreamDecoder();
        cc.projectargus.libargus.internal.ArgusUtf8StreamDecoder legacyDecoder =
            new cc.projectargus.libargus.internal.ArgusUtf8StreamDecoder();

        List<String> publicChunks = new ArrayList<>();
        List<String> legacyChunks = new ArrayList<>();
        for (int i = 0; i < utf8.length; i++) {
            publicDecoder.accept(utf8, i, 1, publicChunks::add);
            legacyDecoder.accept(utf8, i, 1, legacyChunks::add);
        }

        assertEquals(sample, publicDecoder.finish());
        assertEquals(sample, legacyDecoder.finish());
        assertEquals(publicChunks, legacyChunks);
    }

    @Test
    void testStopSequenceDetectorPublicAndDeprecatedShimEquivalence() {
        List<String> stops = List.of("<|im_end|>", "Observation:");
        String[] pieces = {"Hello", " wor", "ld<|", "im_e", "nd|>trailing"};

        ArgusStopSequenceDetector pub = new ArgusStopSequenceDetector(stops);
        cc.projectargus.libargus.internal.ArgusStopSequenceDetector legacy =
            new cc.projectargus.libargus.internal.ArgusStopSequenceDetector(stops);

        List<String> pubEmitted = new ArrayList<>();
        List<String> legacyEmitted = new ArrayList<>();
        for (String piece : pieces) {
            boolean pubCont = pub.acceptPiece(piece, s -> { pubEmitted.add(s); return true; });
            boolean legCont = legacy.acceptPiece(piece, s -> { legacyEmitted.add(s); return true; });
            assertEquals(pubCont, legCont);
            if (!pubCont) {
                break;
            }
        }

        assertEquals("Hello world", pub.finish(null));
        assertEquals("Hello world", legacy.finish(null));
        assertEquals("<|im_end|>", pub.matchedStopSequence());
        assertEquals("<|im_end|>", legacy.matchedStopSequence());
        assertEquals(pubEmitted, legacyEmitted);
    }
}
