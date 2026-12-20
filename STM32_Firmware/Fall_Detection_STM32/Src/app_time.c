#include "main.h"
#include "app_time.h"
#include "stm32f1xx_it.h"
static volatile uint32_t ticks;
static volatile bool edge;
void TIM2_IRQHandler(void) { TIM2->SR = 0U; ++ticks; }
void EXTI1_IRQHandler(void) { EXTI->PR = GPIO_PIN_1; edge = true; }
uint32_t app_tick(void) { return ticks; }
void app_time_init(void)
{
    GPIO_InitTypeDef g = {0};
    __HAL_RCC_TIM2_CLK_ENABLE();
    TIM2->PSC = 7199U; TIM2->ARR = 9U; TIM2->EGR = TIM_EGR_UG;
    TIM2->SR = 0U; TIM2->DIER = TIM_DIER_UIE;
    HAL_NVIC_SetPriority(TIM2_IRQn, 2U, 0U); HAL_NVIC_EnableIRQ(TIM2_IRQn);
    TIM2->CR1 = TIM_CR1_CEN;
    __HAL_RCC_AFIO_CLK_ENABLE();
    g.Pin = GPIO_PIN_1; g.Mode = GPIO_MODE_IT_FALLING; g.Pull = GPIO_PULLUP;
    HAL_GPIO_Init(GPIOB, &g);
    HAL_NVIC_SetPriority(EXTI1_IRQn, 2U, 0U); HAL_NVIC_EnableIRQ(EXTI1_IRQn);
    IWDG->KR = 0xCCCCU; IWDG->KR = 0x5555U;
    IWDG->PR = 3U; IWDG->RLR = 1249U;
    IWDG->KR = 0xAAAAU;
}
void app_watchdog_feed(void) { IWDG->KR = 0xAAAAU; }
bool app_button_event(uint32_t now)
{
    static bool pending;
    static uint32_t low_since;
    bool result = false;
    if (edge) { edge = false; pending = true; low_since = now; }
    if (pending)
    {
        if (HAL_GPIO_ReadPin(GPIOB, GPIO_PIN_1) != GPIO_PIN_RESET) { pending = false; }
        else if ((now - low_since) >= 20U) { pending = false; result = true; }
        else { /* Debounce. */ }
    }
    return result;
}
