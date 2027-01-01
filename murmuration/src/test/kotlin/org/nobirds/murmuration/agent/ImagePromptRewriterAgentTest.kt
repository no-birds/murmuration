package org.nobirds.murmuration.agent

import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.runBlocking
import org.junit.jupiter.api.Test
import org.nobirds.murmuration.llm.Llm
import org.nobirds.murmuration.llm.Modality
import org.nobirds.murmuration.prompt.ImagePromptSettings
import org.nobirds.murmuration.prompt.MessagePart
import org.nobirds.murmuration.prompt.PolicyCategory
import org.nobirds.murmuration.prompt.PolicyViolationException
import org.nobirds.murmuration.prompt.Prompt
import org.nobirds.murmuration.prompt.PromptBuilder
import org.nobirds.murmuration.prompt.PromptCacheStrategy
import org.nobirds.murmuration.prompt.PromptContentType
import org.nobirds.murmuration.prompt.PromptExecutionEvent
import org.nobirds.murmuration.prompt.PromptExecutor
import org.nobirds.murmuration.prompt.TextPromptPart
import org.nobirds.murmuration.prompt.buildPrompt
import org.nobirds.murmuration.prompt.fileUri
import org.nobirds.murmuration.prompt.image
import org.nobirds.murmuration.prompt.model
import org.nobirds.murmuration.prompt.system
import org.nobirds.murmuration.prompt.text
import org.nobirds.murmuration.prompt.user
import kotlin.test.assertContains
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertIs
import kotlin.test.assertSame
import kotlin.time.Duration
import kotlin.time.Duration.Companion.seconds

/**
 * Contract of [ImagePromptRewriterAgent]: the rewritten prompt differs from the rejected one only in
 * the `USER` text. A lost reference image or system rule does not fail the next attempt — it silently
 * draws the wrong picture, so every test compares the whole prompt.
 */
class ImagePromptRewriterAgentTest {

    private val textLlm = Llm("test", "test", "text", "1", stable = true, model = "text-model")

    private val imageLlm = Llm(
        "test", "test", "image", "1", stable = true, model = "image-model",
        inputModalities = setOf(Modality.Text, Modality.Image),
        outputModalities = setOf(Modality.Text, Modality.Image),
    )

    private val sketch = byteArrayOf(1, 2, 3)

    private val textPrompts = mutableListOf<Prompt>()

    private val textExecutor = PromptExecutor { prompt ->
        flow {
            textPrompts += prompt
            emit(started(prompt))
            emit(PromptExecutionEvent.PartReceived(MessagePart.Text("a calm knight")))
            emit(PromptExecutionEvent.Completed("STOP"))
        }
    }

    private val rewriter = ImagePromptRewriterAgent(textExecutor, textLlm)

    /** Rejects the first prompt and draws a token for the next ones; every prompt is added to [received]. */
    private fun rejectingOnce(received: MutableList<Prompt>) = PromptExecutor { prompt ->
        flow {
            received += prompt
            if (received.size == 1) throw rejection(prompt)

            emit(started(prompt))
            emit(PromptExecutionEvent.PartReceived(MessagePart.File(uri = "gs://token", mimeType = "image/png")))
            emit(PromptExecutionEvent.Completed("STOP"))
        }
    }

    private fun started(prompt: Prompt) =
        PromptExecutionEvent.PromptStarted(prompt.llm.model, prompt.llm.model, requestMessages = emptyList())

    private fun rejection(prompt: Prompt) =
        PolicyViolationException(prompt, PolicyCategory.PROHIBITED, "IMAGE_PROHIBITED_CONTENT", "Blocked", null)

    private fun imagePrompt(block: PromptBuilder.() -> Unit): Prompt = buildPrompt {
        llm = imageLlm
        settings = ImagePromptSettings(streamIdleTimeout = 7.seconds)
        block()
    }

    private fun rewrite(prompt: Prompt): Prompt = runBlocking {
        executePipeline { execute(rewriter, rejection(prompt)) }
    }

    private fun Prompt.texts(type: PromptContentType): List<String> =
        content.filter { it.type == type }
            .flatMap { it.parts }
            .filterIsInstance<TextPromptPart>()
            .map { it.text }

    @Test
    fun `images before and after the text keep their places`() {
        val rewritten = rewrite(
            imagePrompt {
                user {
                    fileUri("gs://portrait", mimeType = "image/png")
                    text("a bloody knight")
                    image(sketch, "image/png", cacheStrategy = PromptCacheStrategy.PIPELINE)
                }
            }
        )

        assertEquals(
            imagePrompt {
                user {
                    fileUri("gs://portrait", mimeType = "image/png")
                    text("a calm knight")
                    image(sketch, "image/png", cacheStrategy = PromptCacheStrategy.PIPELINE)
                }
            },
            rewritten,
        )
    }

    @Test
    fun `system and model messages stay as they were`() {
        val rewritten = rewrite(
            imagePrompt {
                system { text("no logos", cacheStrategy = PromptCacheStrategy.PIPELINE) }
                model { text("I draw tokens") }
                user { text("a bloody knight") }
            }
        )

        assertEquals(
            imagePrompt {
                system { text("no logos", cacheStrategy = PromptCacheStrategy.PIPELINE) }
                model { text("I draw tokens") }
                user { text("a calm knight") }
            },
            rewritten,
        )
    }

    @Test
    fun `several user texts become one in the place of the first`() {
        val rewritten = rewrite(
            imagePrompt {
                user { fileUri("gs://portrait", mimeType = "image/png") }
                user {
                    text("a bloody knight", cacheStrategy = PromptCacheStrategy.PIPELINE)
                    fileUri("gs://scheme", mimeType = "image/png")
                    text("with a severed head")
                }
                user { text("on a battlefield") }
                user {
                    text("in this style")
                    fileUri("gs://style", mimeType = "image/png")
                }
            }
        )

        assertEquals(
            imagePrompt {
                user { fileUri("gs://portrait", mimeType = "image/png") }
                user {
                    text("a calm knight", cacheStrategy = PromptCacheStrategy.PIPELINE)
                    fileUri("gs://scheme", mimeType = "image/png")
                }
                user { fileUri("gs://style", mimeType = "image/png") }
            },
            rewritten,
        )
        assertEquals(
            listOf("ORIGINAL IMAGE PROMPT:\na bloody knight\nwith a severed head\non a battlefield\nin this style"),
            textPrompts.single().texts(PromptContentType.USER),
        )
    }

    @Test
    fun `a prompt of one text is replaced by the rewritten text`() {
        val rewritten = rewrite(imagePrompt { user { text("a bloody knight") } })

        assertEquals(imagePrompt { user { text("a calm knight") } }, rewritten)
    }

    @Test
    fun `the default instruction keeps image references and legends and adds no images`() {
        rewrite(imagePrompt { user { text("a bloody knight") } })

        val instruction = textPrompts.single().texts(PromptContentType.SYSTEM).single()

        listOf(
            "- references to attached images, if the prompt has any, with their numbers and order,",
            "- every legend entry, with its color, symbol or label exactly as is; reword its description only if it triggered the rejection.",
            "You cannot see the images the prompt refers to, but they stay attached to it. " +
                "Do not mention images the prompt does not mention.",
        ).forEach { assertContains(instruction.lines(), it) }
    }

    @Test
    fun `a prompt without user text fails with the original rejection and does not call the text model`() {
        val received = rejection(
            imagePrompt {
                model { text("Draw a token from the portrait") }
                user { fileUri("gs://portrait", mimeType = "image/png") }
            }
        )

        val thrown = assertFailsWith<PolicyViolationException> {
            runBlocking { executePipeline { execute(rewriter, received) } }
        }

        assertSame(received, thrown)
        assertEquals(0, textPrompts.size)
    }

    @Test
    fun `withRetry runs an image agent again when its rejected prompt has no user text`() {
        val imagePrompts = mutableListOf<Prompt>()
        val agent = imageAgent<String>(imageLlm, rejectingOnce(imagePrompts), rewriter = rewriter) { _, portrait ->
            model { text("Draw a token from the portrait") }
            user { fileUri(portrait, mimeType = "image/png") }
        }.withRetry(initialBackoff = Duration.ZERO)

        val response = runBlocking { executePipeline { execute(agent, "gs://portrait") } }

        assertEquals("gs://token", assertIs<ImageAgentResponse.File>(response).uri)
        assertEquals(0, textPrompts.size)

        assertEquals(2, imagePrompts.size)

        val (rejected, retried) = imagePrompts
        assertEquals(rejected, retried)
    }

    @Test
    fun `an image agent retries a rejected prompt with the rewritten text and the same image`() {
        val imagePrompts = mutableListOf<Prompt>()
        val agent = imageAgent<String>(imageLlm, rejectingOnce(imagePrompts), rewriter = rewriter) { _, subject ->
            system { text("no logos") }
            user {
                fileUri("gs://portrait", mimeType = "image/png")
                text(subject)
            }
        }

        val response = runBlocking { executePipeline { execute(agent, "a bloody knight") } }

        assertEquals("gs://token", assertIs<ImageAgentResponse.File>(response).uri)
        assertEquals(1, textPrompts.size)
        assertEquals(2, imagePrompts.size)

        val (rejected, retried) = imagePrompts
        assertEquals(
            buildPrompt {
                llm = imageLlm
                settings = rejected.settings
                system { text("no logos") }
                user {
                    fileUri("gs://portrait", mimeType = "image/png")
                    text("a calm knight")
                }
            },
            retried,
        )
    }
}
