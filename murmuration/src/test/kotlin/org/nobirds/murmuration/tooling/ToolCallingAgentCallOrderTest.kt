package org.nobirds.murmuration.tooling

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.JsonPrimitive
import org.junit.jupiter.api.Test
import org.nobirds.murmuration.agent.execute
import org.nobirds.murmuration.agent.executePipeline
import org.nobirds.murmuration.llm.Llm
import org.nobirds.murmuration.prompt.CallIds
import org.nobirds.murmuration.prompt.MessagePart
import org.nobirds.murmuration.prompt.PromptExecutionEvent.Completed
import org.nobirds.murmuration.prompt.PromptExecutionEvent.PartReceived
import org.nobirds.murmuration.prompt.PromptExecutionEvent.PromptStarted
import org.nobirds.murmuration.prompt.PromptExecutor
import org.nobirds.murmuration.prompt.PromptGenerator
import org.nobirds.murmuration.prompt.text
import org.nobirds.murmuration.prompt.user
import java.util.Collections
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import kotlin.test.assertEquals

/**
 * How the calls of one model response reach the tools, through the real [ToolCallingAgent] on a
 * multi-threaded dispatcher. [ToolCallSchedulerTest] submits the calls itself, so it cannot see the
 * agent handing them to the scheduler in the wrong order.
 */
class ToolCallingAgentCallOrderTest {

    private val fakeLlm = Llm(provider = "test", family = "test", name = "test", version = "1", stable = true, model = "test-model")

    class RecordingTool {
        val executed: MutableList<String> = Collections.synchronizedList(mutableListOf())

        @Instrument("Records the value.")
        fun record(@InstrumentParam("Any value") value: String): String {
            executed += value
            return value
        }
    }

    /** Blocks its thread, as a tool without suspension points does, until the stream is read further. */
    class BlockingTool(private val nextPartRead: CountDownLatch) {
        val sawNextPart: MutableList<Boolean> = Collections.synchronizedList(mutableListOf())

        @Instrument("Waits for the next part of the response.")
        fun waitForNextPart(): String {
            sawNextPart += nextPartRead.await(5, TimeUnit.SECONDS)
            return "done"
        }
    }

    @Test
    fun `calls of one response run in the order the model issued them`() {
        val issued = (1..CALLS).map { "call-$it" }
        val executor = PromptExecutor {
            flow {
                emit(PromptStarted(modelName = "test-model", requestedModelName = "test-model", requestMessages = emptyList()))
                issued.forEach { value ->
                    emit(PartReceived(MessagePart.ToolCall("record", mapOf("value" to JsonPrimitive(value)), callId = CallIds.mint())))
                }
                emit(Completed(finishReason = "STOP"))
            }
        }
        val agent = toolCallingAgent<Unit, RecordingTool>(
            llm = fakeLlm, executor = executor, name = "OrderAgent", maxTurns = 1,
        ) { _, _, _ -> user { text("test prompt") } }

        repeat(REPETITIONS) { repetition ->
            val tool = RecordingTool()

            runBlocking(Dispatchers.Default) {
                executePipeline { execute(agent, ToolCallingInput(Unit, tool)) }
            }

            assertEquals(issued, tool.executed.toList(), "repetition $repetition")
        }
    }

    @Test
    fun `a blocking tool under the parallel scheduler does not hold up the reading of the stream`() {
        val nextPartRead = CountDownLatch(1)
        val executor = PromptExecutor {
            flow {
                emit(PromptStarted(modelName = "test-model", requestedModelName = "test-model", requestMessages = emptyList()))
                emit(PartReceived(MessagePart.ToolCall("waitForNextPart", emptyMap(), callId = CallIds.mint())))
                emit(PartReceived(MessagePart.Text("next part")))
                nextPartRead.countDown()
                emit(Completed(finishReason = "STOP"))
            }
        }
        val agent = ToolCallingAgent<Unit, BlockingTool>(
            promptExecutor = executor,
            promptGenerator = PromptGenerator.build(fakeLlm) { _, _ -> user { text("test prompt") } },
            name = "ParallelAgent",
            maxTurns = 1,
            toolCallScheduler = ParallelToolCallScheduler(),
        )
        val tool = BlockingTool(nextPartRead)

        runBlocking(Dispatchers.Default) {
            executePipeline { execute(agent, ToolCallingInput(Unit, tool)) }
        }

        assertEquals(listOf(true), tool.sawNextPart.toList(), "the next part must be read while the tool is still running")
    }

    private companion object {
        const val CALLS = 8
        const val REPETITIONS = 100
    }
}
