package cc.projectargus.libargus.internal;

import java.util.Collection;
import java.util.function.Predicate;

/**
 * Deprecated forwarding shim for {@link cc.projectargus.libargus.text.ArgusStopSequenceDetector}.
 *
 * @deprecated Graduated to the public {@link cc.projectargus.libargus.text.ArgusStopSequenceDetector}
 *             package in {@code 2.5.0}. Retained for binary and source compatibility during {@code 2.x}.
 */
@Deprecated(since = "2.5.0", forRemoval = true)
public final class ArgusStopSequenceDetector {

    private final cc.projectargus.libargus.text.ArgusStopSequenceDetector delegate;

    public ArgusStopSequenceDetector(Collection<String> stopSequences) {
        this.delegate = new cc.projectargus.libargus.text.ArgusStopSequenceDetector(stopSequences);
    }

    public boolean acceptPiece(String piece, Predicate<String> shouldContinue) {
        return delegate.acceptPiece(piece, shouldContinue);
    }

    public String finish(Predicate<String> shouldContinue) {
        return delegate.finish(shouldContinue);
    }

    public String matchedStopSequence() {
        return delegate.matchedStopSequence();
    }

    public boolean isStoppedByStopSequence() {
        return delegate.isStoppedByStopSequence();
    }

    public boolean isStoppedByCallback() {
        return delegate.isStoppedByCallback();
    }
}
