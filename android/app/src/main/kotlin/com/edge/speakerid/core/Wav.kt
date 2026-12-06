package com.edge.speakerid.core

import java.io.File
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** Minimal 16-bit PCM mono WAV reader/writer (golden clips, saved enrollment recordings). */
object Wav {
    data class Pcm(val sampleRate: Int, val samples: ShortArray) {
        /** Same conversion as the export script: int16 / 32768. */
        fun toFloat() = FloatArray(samples.size) { samples[it] / 32768f }
    }

    fun read(input: InputStream): Pcm {
        val bytes = input.readBytes()
        val b = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        fun tag(at: Int) = String(bytes, at, 4, Charsets.US_ASCII)
        require(bytes.size >= 12 && tag(0) == "RIFF" && tag(8) == "WAVE") { "not a WAV file" }
        var pos = 12
        var rate = -1
        var channels = -1
        var bits = -1
        while (pos + 8 <= bytes.size) {
            val id = tag(pos)
            val len = b.getInt(pos + 4)
            val body = pos + 8
            when (id) {
                "fmt " -> {
                    require(b.getShort(body).toInt() == 1) { "only PCM WAV supported" }
                    channels = b.getShort(body + 2).toInt()
                    rate = b.getInt(body + 4)
                    bits = b.getShort(body + 14).toInt()
                }
                "data" -> {
                    require(channels == 1 && bits == 16) { "need 16-bit mono, got $bits-bit $channels ch" }
                    val n = minOf(len, bytes.size - body) / 2
                    val out = ShortArray(n) { b.getShort(body + 2 * it) }
                    return Pcm(rate, out)
                }
            }
            pos = body + len + (len and 1)
        }
        throw IllegalArgumentException("WAV has no data chunk")
    }

    fun write(file: File, samples: FloatArray, sampleRate: Int) {
        val pcm = ByteBuffer.allocate(samples.size * 2).order(ByteOrder.LITTLE_ENDIAN)
        for (v in samples) pcm.putShort((v * 32768f).toInt().coerceIn(-32768, 32767).toShort())
        val data = pcm.array()
        val h = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN)
        h.put("RIFF".toByteArray()).putInt(36 + data.size).put("WAVE".toByteArray())
        h.put("fmt ".toByteArray()).putInt(16).putShort(1).putShort(1).putInt(sampleRate)
            .putInt(sampleRate * 2).putShort(2).putShort(16)
        h.put("data".toByteArray()).putInt(data.size)
        file.parentFile?.mkdirs()
        file.outputStream().use { it.write(h.array()); it.write(data) }
    }
}
