package com.edge.speakerid

import android.annotation.SuppressLint
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.util.Log

/**
 * 16 kHz mono PCM16 microphone capture on a background thread.
 *
 * VOICE_RECOGNITION is used because Android specifies it as the source with
 * minimal processing (no aggressive AGC/noise suppression), which keeps the
 * signal closest to the recordings the threshold was calibrated on. Recording
 * directly at 16 kHz avoids a resampler whose output would differ from the
 * Python pipeline.
 */
class MicRecorder(
    private val onChunk: (FloatArray) -> Unit,
    private val onError: (String) -> Unit,
) {
    @Volatile private var running = false
    private var thread: Thread? = null

    val isRunning: Boolean get() = running

    @SuppressLint("MissingPermission") // caller checks RECORD_AUDIO before start()
    fun start() {
        if (running) return
        val minBuf = AudioRecord.getMinBufferSize(SAMPLE_RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT)
        if (minBuf <= 0) {
            onError("This device does not support 16 kHz mono recording")
            return
        }
        val rec = try {
            AudioRecord(
                MediaRecorder.AudioSource.VOICE_RECOGNITION, SAMPLE_RATE,
                AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT,
                maxOf(minBuf, CHUNK * 2 * 4),
            )
        } catch (e: Exception) {
            onError("Cannot open microphone: ${e.message}")
            return
        }
        if (rec.state != AudioRecord.STATE_INITIALIZED) {
            rec.release()
            onError("Microphone could not be initialised (in use by another app?)")
            return
        }
        running = true
        thread = Thread({
            val buf = ShortArray(CHUNK)
            try {
                rec.startRecording()
                while (running) {
                    val n = rec.read(buf, 0, buf.size)
                    when {
                        n > 0 -> onChunk(FloatArray(n) { buf[it] / 32768f })
                        n < 0 -> { onError("Microphone read error $n"); break }
                    }
                }
            } catch (e: Exception) {
                Log.e(TAG, "recording failed", e)
                onError("Recording failed: ${e.message}")
            } finally {
                running = false
                try { rec.stop() } catch (_: Exception) {}
                rec.release()
            }
        }, "mic").apply { start() }
    }

    fun stop() {
        running = false
        thread?.join(1000)
        thread = null
    }

    companion object {
        const val SAMPLE_RATE = 16_000
        const val CHUNK = 1600 // 100 ms
        private const val TAG = "MicRecorder"
    }
}
