package org.nobirds.murmuration.gemini

import org.junit.jupiter.api.Test
import org.nobirds.murmuration.llm.Caching
import org.nobirds.murmuration.llm.Thinking
import org.nobirds.murmuration.llm.ThinkingMode
import org.nobirds.murmuration.llm.ToolCalling
import org.nobirds.murmuration.llm.capability
import org.nobirds.murmuration.llm.clampThinkingLevel
import org.nobirds.murmuration.prompt.ThinkingLevel
import kotlin.test.assertEquals
import kotlin.test.assertNotNull

/** Checks Gemini Helium on both providers: resolution by id, pricing, thinking tiers and implicit-only caching. */
class GeminiHeliumModelTest {

    private val models = listOf("vertex", "google").map { GeminiLlms.findModel(it, "gemini-helium") }

    @Test
    fun `helium has the global standard pricing and no storage rate`() {
        for (llm in models) {
            val pricing = assertNotNull(llm.pricingProfile)
            assertEquals(1.5, pricing.inputPricePerMillion, "${llm.provider} input")
            assertEquals(0.075, pricing.cachedInputPricePerMillion, "${llm.provider} cached")
            assertEquals(7.5, pricing.outputPricePerMillion, "${llm.provider} output")
            assertEquals(0.0, pricing.cacheStoragePricePerMillionPerHour, "${llm.provider} storage")
        }
    }

    @Test
    fun `helium accepts MINIMAL as it is`() {
        val tiers = setOf(ThinkingLevel.MINIMAL, ThinkingLevel.LOW, ThinkingLevel.MEDIUM, ThinkingLevel.HIGH)
        for (llm in models) {
            val supported = llm.capability<Thinking>()?.modes
                ?.filterIsInstance<ThinkingMode.Level>()?.firstOrNull()?.supported
            assertEquals(tiers, supported, llm.provider)
            assertEquals(ThinkingLevel.MINIMAL, llm.clampThinkingLevel(ThinkingLevel.MINIMAL), llm.provider)
        }
    }

    @Test
    fun `helium calls tools and caches implicitly only`() {
        for (llm in models) {
            assertEquals(4096, llm.capability<Caching>()?.minTokens, llm.provider)
            assertEquals(false, llm.capability<Caching>()?.explicit, llm.provider)
            assertNotNull(llm.capability<ToolCalling>(), llm.provider)
        }
    }
}
