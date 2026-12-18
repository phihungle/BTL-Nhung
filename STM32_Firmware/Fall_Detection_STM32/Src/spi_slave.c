#include "spi_slave.h"
#include "spi_packet.h"
#include "spi.h"
#include "alert_fsm.h"
#include "app_time.h"
static volatile uint8_t rx[6];
static uint8_t tx[6];
static volatile uint8_t received;
static volatile uint8_t sent;
static volatile bool bad;
static volatile bool ready;
static uint32_t last_valid;
static uint32_t spi_cr1;
static uint8_t ack_seq;
static bool have_event;
static volatile bool waiting_idle;
/* Jetson sends a continuous 6-byte burst every ~67 ms at 15 Hz.
 * A >=3 ms receive gap is a secondary frame boundary if NSS remains low. */
#define SPI_RX_GAP_MS (3U)
static volatile uint32_t last_rx_tick;
static volatile bool ready_from_gap;
static bool nss_high(void)
{
    return (GPIOA->IDR & GPIO_PIN_4) != 0U;
}
static void arm(bool allow_low)
{
    HAL_NVIC_DisableIRQ(SPI1_IRQn);
    SPI1->CR2 = 0U;
    /* Normally rearm only when NSS is high. The gap recovery path may
     * rearm with NSS low after the documented clock-free interval. */
    if (!allow_low && !nss_high())
    {
        waiting_idle = true;
        last_rx_tick = app_tick();
        return;
    }
    waiting_idle = false;
    __HAL_RCC_SPI1_FORCE_RESET();
    __HAL_RCC_SPI1_RELEASE_RESET();
    SPI1->CR1 = spi_cr1;
    received = 0U; sent = 1U; bad = false;
    last_rx_tick = app_tick();
    SPI1->CR1 |= SPI_CR1_SPE;
    SPI1->DR = (uint32_t)tx[0];
    HAL_NVIC_ClearPendingIRQ(SPI1_IRQn);
    SPI1->CR2 = SPI_CR2_RXNEIE | SPI_CR2_TXEIE | SPI_CR2_ERRIE;
    HAL_NVIC_EnableIRQ(SPI1_IRQn);
}
void spi_slave_init(void)
{
    GPIO_InitTypeDef g = {0};
    __HAL_RCC_AFIO_CLK_ENABLE();
    __HAL_RCC_GPIOC_CLK_ENABLE();
    g.Pin = GPIO_PIN_13; g.Mode = GPIO_MODE_OUTPUT_PP; g.Speed = GPIO_SPEED_FREQ_LOW;
    HAL_GPIO_Init(GPIOC, &g);
    HAL_GPIO_WritePin(GPIOC, GPIO_PIN_13, GPIO_PIN_SET);
    g.Pin = GPIO_PIN_4; g.Mode = GPIO_MODE_IT_RISING; g.Pull = GPIO_PULLUP;
    HAL_GPIO_Init(GPIOA, &g);
    HAL_NVIC_SetPriority(EXTI4_IRQn, 0U, 0U);
    __HAL_GPIO_EXTI_CLEAR_IT(GPIO_PIN_4);
    HAL_NVIC_ClearPendingIRQ(EXTI4_IRQn);
    spi_cr1 = SPI1->CR1 & ~SPI_CR1_SPE;
    last_valid = app_tick();
    encode_response(tx, 0U, 0U, 0U);
    arm(false);
    HAL_NVIC_EnableIRQ(EXTI4_IRQn);
}
void spi_slave_irq(void)
{
    uint32_t sr = SPI1->SR;
    if ((sr & SPI_SR_RXNE) != 0U)
    {
        uint8_t b = (uint8_t)SPI1->DR;
        last_rx_tick = app_tick();
        if (received < 6U) { rx[received] = b; ++received; }
        else { bad = true; }
    }
    if ((sr & SPI_SR_OVR) != 0U) { (void)SPI1->DR; (void)SPI1->SR; bad = true; last_rx_tick = app_tick(); }
    if (((sr & SPI_SR_TXE) != 0U) && ((SPI1->CR2 & SPI_CR2_TXEIE) != 0U))
    {
        if (sent < 6U) { SPI1->DR = (uint32_t)tx[sent]; ++sent; }
        else { SPI1->CR2 &= ~SPI_CR2_TXEIE; }
    }
}
/* Called only from the NSS ISR or with interrupts masked. */
static void finish_frame(bool from_gap)
{
    HAL_NVIC_DisableIRQ(SPI1_IRQn);
    SPI1->CR2 = 0U;
    spi_slave_irq();
    if (bad || (received != 6U))
    {
        /* Partial/overrun frame: keep previous response and event ACK. */
        ready = false;
        arm(from_gap);
    }
    else
    {
        ready_from_gap = from_gap;
        ready = true;
    }
}
void spi_slave_nss_irq(void)
{
    if (!nss_high() || ready) { return; }
    if (waiting_idle) { arm(false); return; }
    finish_frame(false);
}
void spi_slave_update(uint32_t now)
{
    bool fault;
    uint32_t primask = __get_PRIMASK();
    __disable_irq();
    if (!ready)
    {
        if (waiting_idle && nss_high())
        {
            arm(false);
        }
        else
        {
            /* Service a pending RX byte before checking the inactivity
             * interval. Do not use an older main-loop tick for this test. */
            if ((SPI1->SR & (SPI_SR_RXNE | SPI_SR_OVR)) != 0U)
            {
                spi_slave_irq();
            }
            if ((waiting_idle || bad || (received != 0U)) &&
                ((app_tick() - last_rx_tick) >= SPI_RX_GAP_MS))
            {
                __HAL_GPIO_EXTI_CLEAR_IT(GPIO_PIN_4);
                HAL_NVIC_ClearPendingIRQ(EXTI4_IRQn);
                if (waiting_idle) { arm(true); }
                else { finish_frame(true); }
            }
        }
    }
    __set_PRIMASK(primask);
    if (ready)
    {
        uint8_t flags;
        uint8_t b[6]; FallPacket p;
        bool lost = (now - last_valid) >= 1000U;
        for (uint8_t i = 0U; i < 6U; ++i) { b[i] = rx[i]; }
        if ((!bad) && (received == 6U) && decode_packet(b, &p))
        {
            /* Heartbeats refresh liveness, never acknowledge events.
             * Preserve the last event ACK across heartbeat gaps. */
            last_valid = now;
            if ((p.cmd != CMD_HEARTBEAT) && ((!have_event) || (ack_seq != p.seq)))
            {
                ack_seq = p.seq; have_event = true;
                if (p.cmd == CMD_FALL) { alert_process(EVENT_FALL, now); }
                else if (p.cmd == CMD_UP) { alert_process(EVENT_UP, now); }
                else if (p.cmd == CMD_SELFTEST) { alert_process(EVENT_SELFTEST, now); }
                else { /* No event. */ }
            }
        }
        fault = lost;
        flags = alert_get_flags();
        if (fault) { flags |= 8U; }
        encode_response(tx, (uint8_t)alert_get_state(), flags, ack_seq);
        primask = __get_PRIMASK();
        __disable_irq();
        ready = false;
        arm(ready_from_gap);
        __set_PRIMASK(primask);
    }
    fault = (now - last_valid) >= 1000U;
    HAL_GPIO_WritePin(GPIOC, GPIO_PIN_13, (fault || (((alert_get_flags() & 1U) == 0U) && ((now % 200U) < 100U))) ? GPIO_PIN_RESET : GPIO_PIN_SET);
}
