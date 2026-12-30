package org.nobirds.murmuration.gemini

import com.google.genai.Client
import com.google.genai.types.Content
import com.google.genai.types.GenerateContentConfig
import io.mockk.coEvery
import io.mockk.mockk
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.collect
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.runBlocking
import org.junit.jupiter.api.Test
import org.nobirds.murmuration.llm.Caching
import org.nobirds.murmuration.llm.Capability
import org.nobirds.murmuration.llm.Llm
import org.nobirds.murmuration.prompt.ImageAspectRatio
import org.nobirds.murmuration.prompt.ImageResolution
import org.nobirds.murmuration.prompt.ImageSize
import org.nobirds.murmuration.prompt.Prompt
import org.nobirds.murmuration.prompt.PromptCacheScope
import org.nobirds.murmuration.prompt.PromptCacheStrategy
import org.nobirds.murmuration.prompt.PromptCachingProvider
import org.nobirds.murmuration.prompt.PromptContent
import org.nobirds.murmuration.prompt.PromptContextCacheStorage
import org.nobirds.murmuration.prompt.PromptExecutionEvent
import org.nobirds.murmuration.prompt.PromptMessage
import org.nobirds.murmuration.prompt.PromptSettings
import org.nobirds.murmuration.prompt.buildPrompt
import org.nobirds.murmuration.prompt.cache.CacheBackend
import org.nobirds.murmuration.prompt.cache.CacheManager
import org.nobirds.murmuration.prompt.cache.CreateCacheResult
import org.nobirds.murmuration.prompt.fileUri
import org.nobirds.murmuration.prompt.system
import org.nobirds.murmuration.prompt.text
import org.nobirds.murmuration.prompt.user
import org.nobirds.murmuration.prompt.withImageSize
import kotlin.jvm.optionals.getOrNull
import kotlin.test.assertEquals
import kotlin.test.assertNull
import kotlin.time.Duration
import kotlin.time.Instant

/**
 * An image request to `gemini-nano-banana-3` must reach the model whole and in the order of the prompt:
 * the model has no explicit context cache, and a created one would move the cacheable parts (the rules and
 * the reference image) in front of the picture the prompt calls the first one.
 *
 * The request goes through the real [GeminiClient] and [CacheManager]; only the provider calls are replaced.
 */
class GeminiImplicitCacheImageModelTest {

    /** Hashes and sizes are those of the Gemini backend; creation is counted instead of calling the provider. */
    private class CountingBackend(gemini: CacheBackend) : CacheBackend by gemini {
        var createCalls = 0

        override suspend fun createCache(
            model: String,
            contents: List<PromptContent>,
            settings: PromptSettings?,
            hash: String,
            ttl: Duration,
            scope: PromptCacheScope,
        ): CreateCacheResult {
            createCalls++
            return CreateCacheResult("caches/$createCalls", 5_000, Instant.fromEpochSeconds(4_000_000_000))
        }
    }

    private class SentRequest(val createCalls: Int, val cachedContent: String?, val parts: List<String>)

    private class CapturingStrategy : GeminiResponseStrategy {
        var contents: List<Content> = emptyList()
        var config: GenerateContentConfig? = null

        override fun execute(
            prompt: Prompt,
            modelName: String,
            contents: List<Content>,
            config: GenerateContentConfig,
            cacheResult: PromptCachingProvider.CacheResult?,
            requestMessages: List<PromptMessage>,
            requestedModelName: String,
        ): Flow<PromptExecutionEvent> = flow {
            this@CapturingStrategy.contents = contents
            this@CapturingStrategy.config = config
            emit(PromptExecutionEvent.Completed())
        }
    }

    private fun send(model: Llm): SentRequest = runBlocking {
        val sdkClient = Client.builder().apiKey("test-key-not-used").build()
        val storage = mockk<PromptContextCacheStorage>(relaxUnitFun = true)
        coEvery { storage.findByHash(any(), any()) } returns null

        val backend = CountingBackend(GeminiCacheBackend(sdkClient, GeminiWireKeyLayout.NONE))
        val strategy = CapturingStrategy()
        val client = GeminiClient(
            sdkClient,
            GeminiWireKeyLayout.NONE,
            cachingProvider = CacheManager(backend, storage),
            responseStrategy = strategy,
        )

        client.execute(mapPrompt(model)).collect()

        SentRequest(
            createCalls = backend.createCalls,
            cachedContent = strategy.config?.cachedContent()?.getOrNull(),
            parts = strategy.contents.flatMap { it.parts().getOrNull().orEmpty() }.map { part ->
                part.text().getOrNull() ?: part.fileData().getOrNull()?.fileUri()?.getOrNull() ?: "other"
            },
        )
    }

    private fun mapPrompt(model: Llm): Prompt = buildPrompt {
        llm = model
        system { text("You are a map painter.", cacheStrategy = PromptCacheStrategy.PIPELINE) }
        user {
            text("The first image is the layout.")
            fileUri(LAYOUT, "image/png")
            text(RULES, cacheStrategy = PromptCacheStrategy.PIPELINE)
            fileUri(REFERENCE, "image/png", cacheStrategy = PromptCacheStrategy.PIPELINE)
        }
    }.withImageSize(ImageSize(ImageResolution.HD_1024, ImageAspectRatio.SQUARE_1_1))

    private val models = listOf(GeminiLlms.Gemini.GEMINI_NANO_BANANA_3, GeminiLlms.Vertex.VERTEX_GEMINI_NANO_BANANA_3)

    @Test
    fun `nano banana 3 creates no context cache and keeps the order of the parts`() {
        for (model in models) {
            val request = send(model)

            assertEquals(0, request.createCalls, "provider ${model.provider}")
            assertNull(request.cachedContent, "provider ${model.provider}")
            assertEquals(
                listOf("The first image is the layout.", LAYOUT, RULES, REFERENCE),
                request.parts,
                "provider ${model.provider}",
            )
        }
    }

    @Test
    fun `the same request is cached when the model declares an explicit cache`() {
        // Control: without `explicit = false` this very prompt does reach cache.create and loses its parts.
        for (model in models) {
            val request = send(object : Llm by model {
                override val capabilities: Set<Capability> = setOf(Caching(minTokens = 4096))
            })

            assertEquals(1, request.createCalls, "provider ${model.provider}")
            assertEquals("caches/1", request.cachedContent, "provider ${model.provider}")
            assertEquals(listOf("The first image is the layout.", LAYOUT), request.parts, "provider ${model.provider}")
        }
    }

    private companion object {
        const val LAYOUT = "gs://test/layout.png"
        const val REFERENCE = "gs://test/reference.png"
        const val RULES = "Follow the layout."
    }
}
