package org.nobirds.murmuration.tooling

import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.JsonPrimitive
import org.junit.jupiter.api.Test
import org.nobirds.murmuration.agent.Agent
import org.nobirds.murmuration.agent.execute
import org.nobirds.murmuration.agent.executePipeline
import org.nobirds.murmuration.llm.Llm
import org.nobirds.murmuration.prompt.CallIds
import org.nobirds.murmuration.prompt.MessagePart
import org.nobirds.murmuration.prompt.PromptExecutionEvent.Completed
import org.nobirds.murmuration.prompt.PromptExecutionEvent.Failed
import org.nobirds.murmuration.prompt.PromptExecutionEvent.PartReceived
import org.nobirds.murmuration.prompt.PromptExecutionEvent.PromptStarted
import org.nobirds.murmuration.prompt.PromptExecutor
import org.nobirds.murmuration.prompt.TransientException
import org.nobirds.murmuration.prompt.TransientReason
import org.nobirds.murmuration.prompt.text
import org.nobirds.murmuration.prompt.user
import org.nobirds.murmuration.retry.DefaultRetryStrategy
import org.nobirds.murmuration.retry.RetryPolicy
import kotlin.test.assertContains
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.time.Duration.Companion.milliseconds

/**
 * `refusalStreakLimit` stops an agent that keeps getting the same refusal. The streak is counted in
 * round-trips where nothing was accepted and no refusal was new, so every scenario is a script of
 * round-trips and the number of requests it took.
 */
class ToolCallingAgentRefusalStreakTest {

    /** Accepts, refuses for one of two reasons, and has tools closed by the phase and by a lock. */
    class NodeTool : Stateful<DefaultAgentState, NodeTool>, Builder<NodeTool> {
        override val stateMachine = defaultStateMachine<NodeTool>()
        override val currentState = DefaultAgentState.WORKING

        val terminations = mutableListOf<String>()

        override fun availableTools(state: DefaultAgentState, staticallyAllowed: Set<String>): Set<String> =
            staticallyAllowed - "locked"

        @Instrument("Adds a node.")
        fun add(@InstrumentParam("Any value") value: String): String = when {
            value.startsWith("dead-end") -> "ERROR: the node has no exits"
            value.startsWith("bad-id") -> "ERROR: the id is malformed"
            else -> "added"
        }

        @Instrument("Belongs to another phase.")
        @Phases("FINISHED")
        fun wrongPhase(@InstrumentParam("Any value") value: String): String = value

        @Instrument("Locked in the current substate.")
        fun locked(@InstrumentParam("Any value") value: String): String = value

        override suspend fun transitionTo(nextState: DefaultAgentState): TransitionResult = TransitionResult.Success("ok")

        override suspend fun onForcedTermination(state: DefaultAgentState, reason: String) {
            terminations += reason
        }

        override fun build(): NodeTool = this
    }

    private class ExhaustionRecorder : ToolCallingListener {
        var count = 0
            private set

        override suspend fun onMaxTurnsExhausted(state: AgentState) {
            count++
        }
    }

    /** One request to the model: the calls it answers with, and whether the stream breaks after them. */
    private class Turn(val calls: List<MessagePart>, val breaks: Boolean = false)

    private class Outcome(val requests: Int, val terminations: List<String>, val exhaustions: Int)

    /** Plays [turns] in order; past the end the model answers with plain text. */
    private class Script(private val turns: List<Turn>) {
        var requests = 0
            private set

        val executor = PromptExecutor { _ ->
            flow {
                val turn = turns.getOrNull(requests++) ?: Turn(listOf(MessagePart.Text("done")))

                emit(PromptStarted(modelName = "test-model", requestedModelName = "test-model", requestMessages = emptyList()))
                turn.calls.forEach { emit(PartReceived(it)) }

                if (turn.breaks) emit(Failed(TransientException(TransientReason.NETWORK_TIMEOUT, "stream broke", null)))
                else emit(Completed(finishReason = "STOP"))
            }
        }
    }

    private val fakeLlm = Llm(
        provider = "test", family = "test", name = "test", version = "1", stable = true, model = "test-model",
    )

    private val retry = RetryPolicy(
        strategy = DefaultRetryStrategy,
        maxRetries = 2,
        initialBackoff = 1.milliseconds,
        maxBackoff = 2.milliseconds,
        quotaBackoffs = listOf(1.milliseconds),
    )

    private fun call(name: String, value: String): MessagePart =
        MessagePart.ToolCall(name, mapOf("value" to JsonPrimitive(value)), callId = CallIds.mint())

    private fun add(value: String): MessagePart = call("add", value)

    private fun turn(vararg calls: MessagePart): Turn = Turn(calls.toList())

    private fun broken(vararg calls: MessagePart): Turn = Turn(calls.toList(), breaks = true)

    private fun turns(count: Int, turn: (Int) -> Turn): List<Turn> = List(count, turn)

    private fun play(turns: List<Turn>, limit: Int? = LIMIT, maxTurns: Int = 20): Outcome = runBlocking {
        val script = Script(turns)
        val tool = NodeTool()
        val exhaustion = ExhaustionRecorder()

        val agent = toolCallingAgent<Unit, NodeTool>(
            llm = fakeLlm, executor = script.executor, maxTurns = maxTurns,
            eventListener = exhaustion, roundTripRetry = retry, refusalStreakLimit = limit,
        ) { _, _, _ -> user { text("test prompt") } }

        executePipeline { execute(agent, ToolCallingInput(Unit, tool)) }

        Outcome(script.requests, tool.terminations, exhaustion.count)
    }

    private fun assertStopped(outcome: Outcome, requests: Int, tools: String = "add") {
        assertEquals(requests, outcome.requests)
        assertEquals(listOf("same refusal $LIMIT round-trips in a row: $tools"), outcome.terminations)
        assertEquals(0, outcome.exhaustions, "the stop is not an exhaustion of maxTurns")
    }

    private fun assertRanOut(outcome: Outcome, maxTurns: Int) {
        assertEquals(maxTurns, outcome.requests)
        assertEquals(listOf("maxTurns=$maxTurns exhausted"), outcome.terminations)
        assertEquals(1, outcome.exhaustions)
    }

    @Test
    fun `the same refusal with changing arguments stops the agent`() {
        val variants = listOf("A", "B", "C")
        val script = listOf(turn(add("mill"), add("dead-end"))) +
            turns(15) { turn(add("dead-end ${variants[it % variants.size]}")) }

        assertStopped(play(script), requests = 6)
    }

    @Test
    fun `an accepted correction clears the streak`() {
        val refusals = turns(4) { turn(add("dead-end")) }

        assertRanOut(play(refusals + turn(add("mill")) + refusals, maxTurns = 9), maxTurns = 9)
    }

    @Test
    fun `another refusal of the same tool starts the streak anew`() {
        val script = turns(4) { turn(add("dead-end")) } + turns(15) { turn(add("bad-id")) }

        assertStopped(play(script), requests = 9)
    }

    @Test
    fun `a round-trip that repeats a part of the previous refusals continues the streak`() {
        val script = listOf(turn(add("dead-end"), add("bad-id"))) + turns(15) { turn(add("dead-end")) }

        assertStopped(play(script), requests = 5)
    }

    @Test
    fun `a partly accepted batch is progress`() {
        val script = turns(6) { turn(add("dead-end"), add("mill $it")) }

        assertRanOut(play(script, maxTurns = 6), maxTurns = 6)
    }

    @Test
    fun `a skipped repeat is not progress`() {
        val accepted = turns(2) { turn(add("mill")) }
        val script = accepted + turns(15) { turn(add("dead-end"), add("mill")) }

        assertStopped(play(script), requests = 7)
    }

    @Test
    fun `a round-trip without calls clears the streak`() {
        val refusals = turns(4) { turn(add("dead-end")) }

        assertRanOut(play(refusals + turn(MessagePart.Text("thinking")) + refusals, maxTurns = 9), maxTurns = 9)
    }

    @Test
    fun `several refusals of one batch count as one round-trip`() {
        val script = turns(15) { turn(add("dead-end 1"), add("dead-end 2"), add("dead-end 3")) }

        assertStopped(play(script), requests = 5)
    }

    @Test
    fun `refusals by the phase and by the lock count`() {
        for (tool in listOf("wrongPhase", "locked")) {
            assertStopped(play(turns(15) { turn(call(tool, "$it")) }), requests = 5, tools = tool)
        }
    }

    @Test
    fun `a network retry neither grows nor clears the streak`() {
        val refusal = turn(add("dead-end"))
        val script = turns(2) { refusal } + broken(add("dead-end")) + turns(15) { refusal }

        assertStopped(play(script), requests = 6)
    }

    @Test
    fun `a call accepted before the stream broke counts for the repeated round-trip`() {
        val refusal = turn(add("dead-end"))
        val script = turns(2) { refusal } + broken(add("mill")) + turns(15) { refusal }

        assertStopped(play(script), requests = 9)
    }

    @Test
    fun `without a limit the agent runs until maxTurns`() {
        assertRanOut(play(turns(8) { turn(add("dead-end")) }, limit = null, maxTurns = 8), maxTurns = 8)
    }

    @Test
    fun `a limit that is not positive is refused when the agent is built`() {
        for (limit in listOf(0, -1)) {
            val refusal = assertFailsWith<IllegalArgumentException> { play(emptyList(), limit = limit) }
            assertContains(refusal.message.orEmpty(), "refusalStreakLimit must be positive")
        }
    }

    /** The deprecated `factory` overloads are covered through these: the `tool` ones delegate to them. */
    @Test
    fun `every toolAgent form passes the limit on`() {
        val forms = listOf<(PromptExecutor, NodeTool) -> Agent<Unit, NodeTool>>(
            { executor, tool ->
                toolAgent(
                    fakeLlm, executor, refusalStreakLimit = LIMIT, tool = tool, transform = { _, it -> it },
                ) { _, _: Unit, _ -> user { text("test prompt") } }
            },
            { executor, tool ->
                toolAgent(fakeLlm, executor, refusalStreakLimit = LIMIT, tool = tool) { _, _: Unit, _ -> user { text("test prompt") } }
            },
        )

        for (form in forms) {
            val script = Script(turns(15) { turn(add("dead-end")) })
            runBlocking { executePipeline { execute(form(script.executor, NodeTool()), Unit) } }
            assertEquals(LIMIT, script.requests)
        }

        val script = Script(turns(15) { turn(add("dead-end")) })
        val direct = toolAgent<Unit, NodeTool>(fakeLlm, script.executor, refusalStreakLimit = LIMIT) { _, _, _ -> user { text("test prompt") } }
        runBlocking { executePipeline { execute(direct, ToolCallingInput(Unit, NodeTool())) } }
        assertEquals(LIMIT, script.requests)
    }

    private companion object {
        const val LIMIT = 5
    }
}
