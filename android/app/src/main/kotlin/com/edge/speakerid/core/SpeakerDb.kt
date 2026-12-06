package com.edge.speakerid.core

import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.time.Instant
import java.time.temporal.ChronoUnit

class StoreException(message: String) : Exception(message)

data class ModelInfo(
    val name: String,
    val embeddingDim: Int,
    val sampleRate: Int,
    val checkpointSha256: String,
) {
    fun toJson(): JSONObject = JSONObject()
        .put("name", name).put("embedding_dim", embeddingDim)
        .put("sample_rate", sampleRate).put("checkpoint_sha256", checkpointSha256)

    companion object {
        fun fromJson(o: JSONObject) = ModelInfo(
            o.getString("name"), o.getInt("embedding_dim"), o.getInt("sample_rate"), o.getString("checkpoint_sha256"),
        )
    }
}

/** Enrolled speaker. Embeddings are stored L2-normalised; centroid is derived. */
class Speaker(
    val id: String,
    val label: String,
    val name: String?,
    embeddings: List<FloatArray>,
    val sources: MutableList<String>,
    val createdAt: String,
    var updatedAt: String,
) {
    val embeddings: MutableList<FloatArray> = embeddings.map { Vectors.l2Normalize(it) }.toMutableList()
    var centroid: FloatArray = Vectors.centroid(this.embeddings)
        private set

    init {
        require(sources.size == this.embeddings.size) { "$id: ${sources.size} sources for ${this.embeddings.size} embeddings" }
    }

    val display: String get() = if (name.isNullOrBlank()) label else "$label ($name)"

    fun addSamples(embs: List<FloatArray>, srcs: List<String>) {
        embeddings += embs.map { Vectors.l2Normalize(it) }
        sources += srcs
        centroid = Vectors.centroid(embeddings)
        updatedAt = SpeakerDb.now()
    }

    fun toJson(): JSONObject {
        val stats = JSONObject().put("num_samples", embeddings.size)
        Vectors.meanPairwise(embeddings)?.let { stats.put("mean_pairwise_similarity", it.toDouble()) }
        return JSONObject()
            .put("id", id).put("label", label).put("name", name ?: JSONObject.NULL)
            .put("centroid", floatsToJson(centroid))
            .put("embeddings", JSONArray().apply { embeddings.forEach { put(floatsToJson(it)) } })
            .put("sources", JSONArray(sources))
            .put("stats", stats)
            .put("created_at", createdAt).put("updated_at", updatedAt)
    }

    companion object {
        fun fromJson(o: JSONObject): Speaker {
            try {
                val embs = o.getJSONArray("embeddings").let { a -> (0 until a.length()).map { jsonToFloats(a.getJSONArray(it)) } }
                val srcs = o.getJSONArray("sources").let { a -> (0 until a.length()).map { a.getString(it) } }
                return Speaker(
                    o.getString("id"), o.getString("label"),
                    if (o.isNull("name")) null else o.getString("name"),
                    embs, srcs.toMutableList(), o.getString("created_at"), o.getString("updated_at"),
                )
            } catch (e: org.json.JSONException) {
                throw StoreException("Speaker record invalid: ${e.message}")
            }
        }
    }
}

internal fun floatsToJson(v: FloatArray) = JSONArray().apply { v.forEach { put(it.toDouble()) } }
internal fun jsonToFloats(a: JSONArray) = FloatArray(a.length()) { a.getDouble(it).toFloat() }

/**
 * Speaker database in the same versioned JSON schema as the Python
 * speaker_id/store.py, so databases can move between PC and phone.
 * Refuses to open a database created with a different model.
 */
class SpeakerDb(val model: ModelInfo) {
    val speakers = mutableListOf<Speaker>()
    var settings: JSONObject = JSONObject()
    private var nextIndex = 1

    val size: Int get() = speakers.size

    fun addSpeaker(embs: List<FloatArray>, srcs: List<String>, name: String? = null): Speaker {
        checkEmbeddings(embs, srcs)
        val clean = name?.trim()?.takeIf { it.isNotEmpty() }
        if (clean != null && speakers.any { it.name.equals(clean, ignoreCase = true) }) {
            throw StoreException("A speaker named '$clean' already exists")
        }
        val idx = nextIndex++
        val t = now()
        val s = Speaker("speaker_$idx", "Speaker $idx", clean, embs, srcs.toMutableList(), t, t)
        speakers += s
        return s
    }

    fun remove(id: String): Speaker {
        val s = get(id)
        speakers.remove(s)
        return s
    }

    fun get(id: String): Speaker = speakers.firstOrNull { it.id == id } ?: throw StoreException("Unknown speaker $id")

    private fun checkEmbeddings(embs: List<FloatArray>, srcs: List<String>) {
        if (embs.isEmpty()) throw StoreException("No embeddings supplied")
        if (embs.size != srcs.size) throw StoreException("sources and embeddings length mismatch")
        for (e in embs) {
            if (e.size != model.embeddingDim) throw StoreException("Embedding dim ${e.size} != ${model.embeddingDim}")
            if (e.any { !it.isFinite() }) throw StoreException("Embedding contains NaN/Inf")
        }
    }

    fun toJson(): JSONObject = JSONObject()
        .put("schema_version", SCHEMA_VERSION)
        .put("model", model.toJson())
        .put("settings", settings)
        .put("next_index", nextIndex)
        .put("speakers", JSONArray().apply { speakers.forEach { put(it.toJson()) } })

    /** Atomic save: write a temp file in the same directory, then rename over the target. */
    fun save(file: File) {
        file.parentFile?.mkdirs()
        val tmp = File(file.parentFile, ".${file.name}.tmp")
        FileOutputStream(tmp).use { out ->
            out.write(toJson().toString(1).toByteArray(Charsets.UTF_8))
            out.fd.sync()
        }
        try {
            Files.move(tmp.toPath(), file.toPath(), StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE)
        } catch (e: java.io.IOException) {
            tmp.delete()
            throw StoreException("Could not replace ${file.path}: ${e.message}")
        }
    }

    companion object {
        const val SCHEMA_VERSION = 1

        fun now(): String = Instant.now().truncatedTo(ChronoUnit.SECONDS).toString()

        fun fromJson(text: String, expected: ModelInfo): SpeakerDb {
            val o = try { JSONObject(text) } catch (e: org.json.JSONException) {
                throw StoreException("Speaker database is not valid JSON: ${e.message}")
            }
            if (o.optInt("schema_version", -1) != SCHEMA_VERSION) {
                throw StoreException("Unsupported database schema ${o.opt("schema_version")}")
            }
            val stored = ModelInfo.fromJson(o.getJSONObject("model"))
            if (stored.embeddingDim != expected.embeddingDim || stored.sampleRate != expected.sampleRate ||
                stored.checkpointSha256 != expected.checkpointSha256
            ) {
                throw StoreException("Database was created with a different model; re-enroll speakers")
            }
            val db = SpeakerDb(expected)
            db.settings = o.optJSONObject("settings") ?: JSONObject()
            db.nextIndex = o.optInt("next_index", 1)
            val arr = o.optJSONArray("speakers") ?: JSONArray()
            for (i in 0 until arr.length()) {
                val s = Speaker.fromJson(arr.getJSONObject(i))
                if (s.centroid.size != expected.embeddingDim) throw StoreException("${s.id}: wrong embedding dim")
                db.speakers += s
            }
            return db
        }

        fun load(file: File, expected: ModelInfo): SpeakerDb =
            if (file.isFile) fromJson(file.readText(Charsets.UTF_8), expected) else SpeakerDb(expected)
    }
}
