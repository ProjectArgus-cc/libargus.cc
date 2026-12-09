package cc.projectargus.libargus.internal;

import java.util.function.Consumer;
import java.util.function.Predicate;

/**
 * Deprecated forwarding shim for {@link cc.projectargus.libargus.text.ArgusUtf8StreamDecoder}.
 *
 * @deprecated Graduated to the public {@link cc.projectargus.libargus.text.ArgusUtf8StreamDecoder}
 *             package in {@code 2.5.0}. Retained for binary and source compatibility during {@code 2.x}.
 */
@Deprecated(since = "2.5.0", forRemoval = true)
public final class ArgusUtf8StreamDecoder {

    private final cc.projectargus.libargus.text.ArgusUtf8StreamDecoder delegate;

    public ArgusUtf8StreamDecoder() {
        this.delegate = new cc.projectargus.libargus.text.ArgusUtf8StreamDecoder();
    }

    public ArgusUtf8StreamDecoder(boolean accumulateFullText) {
        this.delegate = new cc.projectargus.libargus.text.ArgusUtf8StreamDecoder(accumulateFullText);
    }

    public void accept(byte[] bytes, int offset, int length, Consumer<String> onPiece) {
        delegate.accept(bytes, offset, length, onPiece);
    }

    public void accept(byte[] bytes, Consumer<String> onPiece) {
        delegate.accept(bytes, onPiece);
    }

    public boolean acceptUntil(byte[] bytes, int offset, int length, Predicate<String> shouldContinue) {
        return delegate.acceptUntil(bytes, offset, length, shouldContinue);
    }

    public boolean acceptUntil(byte[] bytes, Predicate<String> shouldContinue) {
        return delegate.acceptUntil(bytes, shouldContinue);
    }

    public String decode(byte[] bytes, int offset, int length) {
        return delegate.decode(bytes, offset, length);
    }

    public String finish(Consumer<String> onPiece) {
        return delegate.finish(onPiece);
    }

    public String finish() {
        return delegate.finish();
    }

    public void reset() {
        delegate.reset();
    }
}
