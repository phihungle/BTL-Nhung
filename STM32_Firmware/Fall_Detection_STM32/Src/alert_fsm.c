#include "alert_fsm.h"
#include "main.h"
#include "sms_port.h"
#define T_FIRST_SMS (30000U)
#define T_REPEAT_SMS (300000U)
#define N_SMS_TOTAL (4U)
static AlertState state;
static uint32_t t0;
static uint32_t selftest_start;
static bool selftest;
static bool ack;
static uint8_t count;
static uint8_t submitted_count;
/* count tracks scheduled requests; submitted_count tracks confirmed submissions. */
void alert_init(void)
{
    state = STATE_IDLE; count = 0U; submitted_count = 0U; sms_port_init(); ack = false; selftest = false;
    /* TIM4 PWM, 72 MHz timer clock. */
    __HAL_RCC_TIM4_CLK_ENABLE();
    GPIO_InitTypeDef g = {0};
    g.Pin = GPIO_PIN_6; g.Mode = GPIO_MODE_AF_PP; g.Speed = GPIO_SPEED_FREQ_LOW;
    HAL_GPIO_Init(GPIOB, &g);
    TIM4->PSC = 17U; TIM4->ARR = 999U; TIM4->CCR1 = 0U;
    TIM4->CCMR1 = TIM_CCMR1_OC1M_1 | TIM_CCMR1_OC1M_2 | TIM_CCMR1_OC1PE;
    TIM4->CCER = TIM_CCER_CC1E; TIM4->EGR = TIM_EGR_UG;
    TIM4->CR1 = TIM_CR1_CEN;
}
void alert_process(AlertEvent event, uint32_t now)
{
    if ((event == EVENT_CANCEL) && (state != STATE_IDLE))
    {
        sms_port_cancel(); state = STATE_IDLE; ack = true; selftest = false;
    }
    else if (event == EVENT_UP)
    {
        if (((state == STATE_WAIT_ACK) || (state == STATE_SENDING)) &&
            ((submitted_count > 0U) || sms_port_submitted()))
        { sms_port_cancel(); sms_port_request(0U, true); state = STATE_RECOVERY; }
        else { sms_port_cancel(); state = STATE_IDLE; }
        selftest = false;
    }
    else if ((event == EVENT_FALL) && ((state == STATE_IDLE) || (state == STATE_RECOVERY)))
    {
        sms_port_cancel(); state = STATE_ALERT; t0 = now; count = 0U; submitted_count = 0U; ack = false; selftest = false;
    }
    else if ((event == EVENT_SELFTEST) && (state == STATE_IDLE))
    {
        selftest = true; selftest_start = now;
    }
    else { /* No transition. */ }
}
void alert_update(uint32_t now)
{
    uint32_t elapsed = now - t0;
    bool led = false;
    bool buzzer = false;
    sms_port_update(now);
    if (sms_port_remote_ack()) { alert_process(EVENT_CANCEL, now); }
    if ((state == STATE_ALERT) && (elapsed >= T_FIRST_SMS)) { count = 1U; sms_port_request(count, false); state = STATE_SENDING; }
    else if ((state == STATE_SENDING) && sms_port_done())
    { if (sms_port_submitted()) { ++submitted_count; } state = STATE_WAIT_ACK; }
    else if ((state == STATE_RECOVERY) && sms_port_done()) { state = STATE_IDLE; }
    else if (state == STATE_WAIT_ACK)
    {
        if ((count < N_SMS_TOTAL) && (elapsed >= (T_FIRST_SMS + ((uint32_t)count * T_REPEAT_SMS))))
        { ++count; sms_port_request(count, false); state = STATE_SENDING; }
        else if (count == N_SMS_TOTAL) { state = STATE_EXHAUSTED; }
        else { /* Wait. */ }
    }
    else { /* No timer transition. */ }
    if (selftest && ((now - selftest_start) >= 500U)) { selftest = false; }
    if ((state == STATE_ALERT) || (state == STATE_SENDING) || (state == STATE_WAIT_ACK) || (state == STATE_EXHAUSTED))
    {
        uint32_t phase = elapsed % 1100U;
        led = (elapsed % 500U) < 250U;
        if (state == STATE_EXHAUSTED) { buzzer = (elapsed % 5000U) < 150U; }
        else { buzzer = (phase < 150U) || ((phase >= 250U) && (phase < 400U)); }
    }
    else if (selftest) { led = true; buzzer = true; }
    else { /* Outputs off. */ }
    HAL_GPIO_WritePin(LED_GPIO_Port, LED_Pin, led ? GPIO_PIN_SET : GPIO_PIN_RESET);
    TIM4->CCR1 = buzzer ? 500U : 0U;
}
AlertState alert_get_state(void) { return state; }
uint8_t alert_get_flags(void)
{
    uint8_t flags = (uint8_t)(submitted_count << 4U);
    if (sms_port_ok()) { flags |= 1U; }
    if (sms_port_busy()) { flags |= 2U; }
    if (ack) { flags |= 4U; }
    return flags;
}
