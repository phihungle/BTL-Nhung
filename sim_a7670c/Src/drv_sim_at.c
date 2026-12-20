#include "drv_sim_at.h"
#include "sim_config.h"
#include "ring_buffer.h"
#include "main.h"
#include <stddef.h>

#define SIM_LINE_MAX      (128U)
#define SIM_BODY_MAX      (164U)

typedef enum
{
    INIT_ST_PROBE_AT = 0U,
    INIT_ST_PULSE_RST = 1U,
    INIT_ST_WAIT_BOOT = 2U,
    INIT_ST_WAIT_AT = 3U,
    INIT_ST_CFG_ATE0 = 4U,
    INIT_ST_CFG_CREG0 = 5U,
    INIT_ST_CFG_CEREG0 = 6U,
    INIT_ST_CFG_CMGF = 7U,
    INIT_ST_CFG_CSCS = 8U,
    INIT_ST_CFG_CNMI = 9U,
    INIT_ST_CFG_CLIP = 10U,
    INIT_ST_CHECK_NET = 11U,
    INIT_ST_READY = 12U
} sim_init_state_t;

typedef enum
{
    SMS_SUB_IDLE = 0U,
    SMS_SUB_SET_TEXT = 1U,
    SMS_SUB_CMD_CMGS = 2U,
    SMS_SUB_SEND_BODY = 3U,
    SMS_SUB_WAIT_NET_ACK = 4U,
    SMS_SUB_HARD_RESET = 5U
} sms_sub_state_t;

static ring_buf_t s_rx_rb;
static ring_buf_t s_tx_rb;

static uint16_t s_line_len = 0U;

static sim_init_state_t s_init_state = INIT_ST_PROBE_AT;
static uint32_t s_init_t_ms = 0UL;
static uint8_t s_sim_ok = 0U;

static sms_sub_state_t s_sms_state = SMS_SUB_IDLE;
static sms_status_t s_sms_status = SMS_STATUS_IDLE;
static uint32_t s_sms_t_ms = 0UL;
static uint8_t s_sms_retry = 0U;
static char s_sms_body[SIM_BODY_MAX];

static uint8_t s_seen_ok = 0U;
static uint8_t s_seen_error = 0U;
static uint8_t s_seen_prompt = 0U;
static uint8_t s_seen_cmgs = 0U;
static uint8_t s_seen_net_reg = 0U;
static uint8_t s_expect_cmt_body = 0U;
static uint8_t s_remote_ack = 0U;

static void sim_rst_pin_write(uint8_t active_pull_low)
{
    /* PB5 HIGH turns ON NPN transistor -> pulls A7670C RST pin to GND */
    HAL_GPIO_WritePin(GPIOB, GPIO_PIN_5, (active_pull_low != 0U) ? GPIO_PIN_SET : GPIO_PIN_RESET);
}

static void uart_tx_enqueue_byte(uint8_t byte)
{
    __disable_irq();
    (void)ring_buf_push(&s_tx_rb, byte);
    USART1->CR1 |= USART_CR1_TXEIE;
    __enable_irq();
}

static void uart_tx_send_str(const char *str)
{
    if (str != NULL)
    {
        uint32_t idx = 0UL;
        while (str[idx] != '\0')
        {
            uart_tx_enqueue_byte((uint8_t)str[idx]);
            idx++;
        }
    }
}

static uint8_t str_contains(const char *haystack, const char *needle)
{
    uint8_t found = 0U;

    if ((haystack != NULL) && (needle != NULL) && (needle[0] != '\0'))
    {
        uint32_t i = 0UL;
        while ((haystack[i] != '\0') && (found == 0U))
        {
            uint32_t j = 0UL;
            while ((needle[j] != '\0') && (haystack[i + j] == needle[j]))
            {
                j++;
            }
            if (needle[j] == '\0')
            {
                found = 1U;
            }
            i++;
        }
    }

    return found;
}

static char to_upper_ascii(char ch)
{
    char out = ch;
    if ((ch >= 'a') && (ch <= 'z'))
    {
        uint8_t u = (uint8_t)ch;
        u -= 32U;
        out = (char)u;
    }
    return out;
}

static uint8_t str_contains_ci(const char *haystack, const char *needle_upper)
{
    uint8_t found = 0U;

    if ((haystack != NULL) && (needle_upper != NULL) && (needle_upper[0] != '\0'))
    {
        uint32_t i = 0UL;
        while ((haystack[i] != '\0') && (found == 0U))
        {
            uint32_t j = 0UL;
            while ((needle_upper[j] != '\0') &&
                   (to_upper_ascii(haystack[i + j]) == needle_upper[j]))
            {
                j++;
            }
            if (needle_upper[j] == '\0')
            {
                found = 1U;
            }
            i++;
        }
    }

    return found;
}

static uint16_t buf_append_str(char *dst, uint16_t pos, uint16_t max_len, const char *src)
{
    uint16_t p = pos;

    if ((dst != NULL) && (src != NULL))
    {
        uint16_t i = 0U;
        while ((src[i] != '\0') && ((p + 1U) < max_len))
        {
            dst[p] = src[i];
            p++;
            i++;
        }
        if (max_len > 0U)
        {
            dst[p] = '\0';
        }
    }

    return p;
}

static uint16_t buf_append_u32(char *dst, uint16_t pos, uint16_t max_len, uint32_t val)
{
    char digits[12];
    uint8_t cnt = 0U;
    uint32_t v = val;
    uint16_t p = pos;

    if (v == 0UL)
    {
        digits[0] = '0';
        cnt = 1U;
    }
    else
    {
        while ((v > 0UL) && (cnt < 10U))
        {
            digits[cnt] = (char)('0' + (uint8_t)(v % 10UL));
            v /= 10UL;
            cnt++;
        }
    }

    while ((cnt > 0U) && ((p + 1U) < max_len))
    {
        cnt--;
        dst[p] = digits[cnt];
        p++;
    }
    if (max_len > 0U)
    {
        dst[p] = '\0';
    }

    return p;
}

static void clear_cmd_flags(void)
{
    s_seen_ok = 0U;
    s_seen_error = 0U;
    s_seen_prompt = 0U;
    s_seen_cmgs = 0U;
}

static void parse_urc_line(const char *line)
{
    if ((line != NULL) && (line[0] != '\0'))
    {
        if (s_expect_cmt_body != 0U)
        {
            /* 1. Previous line was +CMT: from relative -> check body for ACK / OK */
            s_expect_cmt_body = 0U;
            if ((str_contains_ci(line, "ACK") != 0U) || (str_contains_ci(line, "OK") != 0U))
            {
                s_remote_ack = 1U;
            }
        }
        else if (str_contains(line, "+CMT:") != 0U)
        {
            /* 2. Incoming SMS header (+CMT:) matching last 9 digits of relative's phone */
            if (str_contains(line, APP_RELATIVE_PHONE_LAST9) != 0U)
            {
                s_expect_cmt_body = 1U;
            }
        }
        else if (str_contains(line, "+CLIP:") != 0U)
        {
            /* 3. Incoming VoLTE call (+CLIP:) matching last 9 digits of relative's phone */
            if (str_contains(line, APP_RELATIVE_PHONE_LAST9) != 0U)
            {
                s_remote_ack = 1U;
                if (s_sms_state == SMS_SUB_IDLE)
                {
                    uart_tx_send_str("AT+CHUP\r\n");
                }
            }
        }
        else
        {
            /* 4. Network registration check (+CEREG: x,1 or +CEREG: x,5) */
            if ((str_contains(line, "+CEREG:") != 0U) || (str_contains(line, "+CREG:") != 0U))
            {
                if ((str_contains(line, ",1") != 0U) || (str_contains(line, ",5") != 0U))
                {
                    s_seen_net_reg = 1U;
                }
            }

            /* 5. Standard AT responses */
            if (str_contains(line, "+CMGS:") != 0U)
            {
                s_seen_cmgs = 1U;
            }
            if (str_contains(line, "ERROR") != 0U)
            {
                s_seen_error = 1U;
            }
            if ((line[0] == 'O') && (line[1] == 'K') && (line[2] == '\0'))
            {
                s_seen_ok = 1U;
            }
        }
    }
}

static void drain_rx_buffer(void)
{
    static char s_line_buf[SIM_LINE_MAX];
    uint8_t byte = 0U;

    while (ring_buf_pop(&s_rx_rb, &byte) != 0U)
    {
        /* Detect '>' prompt immediately without waiting for CR/LF */
        if (byte == (uint8_t)'>')
        {
            s_seen_prompt = 1U;
        }

        if ((byte == (uint8_t)'\r') || (byte == (uint8_t)'\n'))
        {
            if (s_line_len > 0U)
            {
                s_line_buf[s_line_len] = '\0';
                parse_urc_line(s_line_buf);
                s_line_len = 0U;
            }
        }
        else if (s_line_len < (SIM_LINE_MAX - 1U))
        {
            s_line_buf[s_line_len] = (char)byte;
            s_line_len++;
        }
        else
        {
            /* Drop oversized line cleanly */
            s_line_len = 0U;
        }
    }
}

static void poll_init_subfsm(uint32_t now_ms)
{
    uint32_t elapsed = (uint32_t)(now_ms - s_init_t_ms);

    switch (s_init_state)
    {
        case INIT_ST_PROBE_AT:
            if (s_seen_ok != 0U)
            {
                clear_cmd_flags();
                uart_tx_send_str("ATE0\r\n");
                s_init_t_ms = now_ms;
                s_init_state = INIT_ST_CFG_ATE0;
            }
            else if (elapsed >= APP_SIM_AT_PROBE_MS)
            {
                /* A7670C powered via 5V header needs PB5 NPN pulse on RST to boot */
                sim_rst_pin_write(1U);
                s_init_t_ms = now_ms;
                s_init_state = INIT_ST_PULSE_RST;
            }
            else
            {
                /* Waiting for AT reply */
            }
            break;

        case INIT_ST_PULSE_RST:
            if (elapsed >= APP_SIM_BOOT_PULSE_MS)
            {
                sim_rst_pin_write(0U);
                s_init_t_ms = now_ms;
                s_init_state = INIT_ST_WAIT_BOOT;
            }
            break;

        case INIT_ST_WAIT_BOOT:
            if (elapsed >= APP_SIM_BOOT_WAIT_MS)
            {
                clear_cmd_flags();
                uart_tx_send_str("AT\r\n");
                s_init_t_ms = now_ms;
                s_init_state = INIT_ST_WAIT_AT;
            }
            break;

        case INIT_ST_WAIT_AT:
            if (s_seen_ok != 0U)
            {
                clear_cmd_flags();
                uart_tx_send_str("ATE0\r\n");
                s_init_t_ms = now_ms;
                s_init_state = INIT_ST_CFG_ATE0;
            }
            else if (elapsed >= 2000UL)
            {
                clear_cmd_flags();
                uart_tx_send_str("AT\r\n");
                s_init_t_ms = now_ms;
            }
            else
            {
                /* Waiting */
            }
            break;

        case INIT_ST_CFG_ATE0:
            if ((s_seen_ok != 0U) || (elapsed >= 1000UL))
            {
                clear_cmd_flags();
                uart_tx_send_str("AT+CREG=0\r\n");
                s_init_t_ms = now_ms;
                s_init_state = INIT_ST_CFG_CREG0;
            }
            break;

        case INIT_ST_CFG_CREG0:
            if ((s_seen_ok != 0U) || (elapsed >= 1000UL))
            {
                clear_cmd_flags();
                uart_tx_send_str("AT+CEREG=0\r\n");
                s_init_t_ms = now_ms;
                s_init_state = INIT_ST_CFG_CEREG0;
            }
            break;

        case INIT_ST_CFG_CEREG0:
            if ((s_seen_ok != 0U) || (elapsed >= 1000UL))
            {
                clear_cmd_flags();
                uart_tx_send_str("AT+CMGF=1\r\n");
                s_init_t_ms = now_ms;
                s_init_state = INIT_ST_CFG_CMGF;
            }
            break;

        case INIT_ST_CFG_CMGF:
            if ((s_seen_ok != 0U) || (elapsed >= 1000UL))
            {
                clear_cmd_flags();
                /* Verified on real A7670C: uses "IRA" (not "GSM") */
                uart_tx_send_str("AT+CSCS=\"IRA\"\r\n");
                s_init_t_ms = now_ms;
                s_init_state = INIT_ST_CFG_CSCS;
            }
            break;

        case INIT_ST_CFG_CSCS:
            if ((s_seen_ok != 0U) || (elapsed >= 1000UL))
            {
                clear_cmd_flags();
                uart_tx_send_str("AT+CNMI=2,2,0,0,0\r\n");
                s_init_t_ms = now_ms;
                s_init_state = INIT_ST_CFG_CNMI;
            }
            break;

        case INIT_ST_CFG_CNMI:
            if ((s_seen_ok != 0U) || (elapsed >= 1000UL))
            {
                clear_cmd_flags();
                uart_tx_send_str("AT+CLIP=1\r\n");
                s_init_t_ms = now_ms;
                s_init_state = INIT_ST_CFG_CLIP;
            }
            break;

        case INIT_ST_CFG_CLIP:
            if ((s_seen_ok != 0U) || (elapsed >= 1000UL))
            {
                clear_cmd_flags();
                s_seen_net_reg = 0U;
                uart_tx_send_str("AT+CEREG?\r\n");
                s_init_t_ms = now_ms;
                s_init_state = INIT_ST_CHECK_NET;
            }
            break;

        case INIT_ST_CHECK_NET:
            if (s_seen_net_reg != 0U)
            {
                s_sim_ok = 1U;
                s_init_state = INIT_ST_READY;
            }
            else if (elapsed >= APP_SIM_CREG_POLL_MS)
            {
                clear_cmd_flags();
                uart_tx_send_str("AT+CEREG?\r\n");
                s_init_t_ms = now_ms;
            }
            else
            {
                /* Waiting for LTE registration */
            }
            break;

        case INIT_ST_READY:
        default:
            break;
    }
}

static void sms_handle_retry_or_fail(uint32_t now_ms, uint8_t send_esc)
{
    if (send_esc != 0U)
    {
        uart_tx_enqueue_byte(0x1BU); /* ESC cancels stuck CMGS prompt */
    }

    s_sms_retry++;
    if (s_sms_retry < APP_SMS_RETRY_MAX)
    {
        clear_cmd_flags();
        uart_tx_send_str("AT+CMGF=1\r\n");
        s_sms_t_ms = now_ms;
        s_sms_state = SMS_SUB_SET_TEXT;
    }
    else
    {
        /* All 3 retries failed -> hard reset SIM via PB5 (200 ms) */
        s_sim_ok = 0U;
        sim_rst_pin_write(1U);
        s_sms_t_ms = now_ms;
        s_sms_state = SMS_SUB_HARD_RESET;
    }
}

static void poll_sms_subfsm(uint32_t now_ms)
{
    uint32_t elapsed = (uint32_t)(now_ms - s_sms_t_ms);

    switch (s_sms_state)
    {
        case SMS_SUB_IDLE:
            break;

        case SMS_SUB_SET_TEXT:
            if (s_seen_ok != 0U)
            {
                clear_cmd_flags();
                uart_tx_send_str("AT+CMGS=\"");
                uart_tx_send_str(APP_RELATIVE_PHONE);
                uart_tx_send_str("\"\r\n");
                s_sms_t_ms = now_ms;
                s_sms_state = SMS_SUB_CMD_CMGS;
            }
            else if ((s_seen_error != 0U) || (elapsed >= APP_SMS_CMD_TIMEOUT_MS))
            {
                sms_handle_retry_or_fail(now_ms, 0U);
            }
            else
            {
                /* Wait OK */
            }
            break;

        case SMS_SUB_CMD_CMGS:
            if (s_seen_prompt != 0U)
            {
                clear_cmd_flags();
                s_sms_t_ms = now_ms;
                s_sms_state = SMS_SUB_SEND_BODY;
            }
            else if ((s_seen_error != 0U) || (elapsed >= APP_SMS_PROMPT_TIMEOUT_MS))
            {
                sms_handle_retry_or_fail(now_ms, 1U);
            }
            else
            {
                /* Wait '>' */
            }
            break;

        case SMS_SUB_SEND_BODY:
            uart_tx_send_str(s_sms_body);
            uart_tx_enqueue_byte(0x1AU); /* Ctrl+Z */
            clear_cmd_flags();
            s_sms_t_ms = now_ms;
            s_sms_state = SMS_SUB_WAIT_NET_ACK;
            break;

        case SMS_SUB_WAIT_NET_ACK:
            if ((s_seen_cmgs != 0U) && (s_seen_ok != 0U))
            {
                s_sim_ok = 1U;
                s_sms_state = SMS_SUB_IDLE;
                s_sms_status = SMS_STATUS_DONE_OK;
            }
            else if ((s_seen_error != 0U) || (elapsed >= APP_SMS_NET_TIMEOUT_MS))
            {
                sms_handle_retry_or_fail(now_ms, 1U);
            }
            else
            {
                /* Waiting for BTS confirmation (non-blocking, IWDG keeps running) */
            }
            break;

        case SMS_SUB_HARD_RESET:
            if (elapsed >= APP_SIM_RESET_PULSE_MS)
            {
                sim_rst_pin_write(0U);
                s_sms_state = SMS_SUB_IDLE;
                s_sms_status = SMS_STATUS_DONE_FAIL;
                /* Re-run SIM init after hard reset */
                s_init_t_ms = now_ms;
                s_init_state = INIT_ST_WAIT_BOOT;
            }
            break;

        default:
            s_sms_state = SMS_SUB_IDLE;
            break;
    }
}

void drv_sim_at_init(uint32_t now_ms)
{
    ring_buf_init(&s_rx_rb);
    ring_buf_init(&s_tx_rb);

    s_line_len = 0U;
    s_sim_ok = 0U;
    s_sms_state = SMS_SUB_IDLE;
    s_sms_status = SMS_STATUS_IDLE;
    s_sms_retry = 0U;
    s_expect_cmt_body = 0U;
    s_remote_ack = 0U;
    clear_cmd_flags();

    sim_rst_pin_write(0U);

    /* Enable direct USART1 RXNE interrupt (robust against HAL overrun lockups) */
    USART1->CR1 |= USART_CR1_RXNEIE;

    /* Probe AT first; if A7670C is in power-off state, PB5 pulse boots it */
    uart_tx_send_str("AT\r\n");
    s_init_t_ms = now_ms;
    s_init_state = INIT_ST_PROBE_AT;
}

void drv_sim_at_usart1_isr(void)
{
    uint32_t sr = USART1->SR;

    /* Clear framing/noise/overrun flags by reading DR when RXNE or error is set */
    if ((sr & (USART_SR_RXNE | USART_SR_ORE | USART_SR_FE | USART_SR_NE)) != 0U)
    {
        uint8_t byte = (uint8_t)(USART1->DR & 0xFFU);
        if ((sr & USART_SR_RXNE) != 0U)
        {
            (void)ring_buf_push(&s_rx_rb, byte);
        }
    }

    if (((sr & USART_SR_TXE) != 0U) && ((USART1->CR1 & USART_CR1_TXEIE) != 0U))
    {
        uint8_t tx_byte = 0U;
        if (ring_buf_pop(&s_tx_rb, &tx_byte) != 0U)
        {
            USART1->DR = tx_byte;
        }
        else
        {
            USART1->CR1 &= ~USART_CR1_TXEIE;
        }
    }
}

void drv_sim_at_poll(uint32_t now_ms)
{
    drain_rx_buffer();

    if (s_sms_state != SMS_SUB_IDLE)
    {
        poll_sms_subfsm(now_ms);
    }
    else if (s_init_state != INIT_ST_READY)
    {
        poll_init_subfsm(now_ms);
    }
    else
    {
        /* Idle & ready, background URC parser stays active via drain_rx_buffer() */
    }
}

static void start_sms_transfer(uint32_t now_ms)
{
    s_sms_retry = 0U;
    s_sms_status = SMS_STATUS_BUSY;
    clear_cmd_flags();
    uart_tx_send_str("AT+CMGF=1\r\n");
    s_sms_t_ms = now_ms;
    s_sms_state = SMS_SUB_SET_TEXT;
}

uint8_t drv_sim_at_request_alert_sms(uint8_t sms_index, uint32_t elapsed_sec, uint32_t now_ms)
{
    uint8_t accepted = 0U;

    if (s_sms_state == SMS_SUB_IDLE)
    {
        uint16_t pos = 0U;
        uint32_t mins = elapsed_sec / 60UL;
        uint32_t secs = elapsed_sec % 60UL;

        /* SPEC 4.7.3: <= 160 chars GSM-7/IRA */
        pos = buf_append_str(s_sms_body, pos, SIM_BODY_MAX, "[CANH BAO NGA #");
        pos = buf_append_u32(s_sms_body, pos, SIM_BODY_MAX, (uint32_t)sms_index);
        pos = buf_append_str(s_sms_body, pos, SIM_BODY_MAX, "/");
        pos = buf_append_u32(s_sms_body, pos, SIM_BODY_MAX, (uint32_t)APP_N_SMS_TOTAL);
        pos = buf_append_str(s_sms_body, pos, SIM_BODY_MAX,
                             "] Phat hien nguoi nha nga bat dong tai phong! Da qua ");
        pos = buf_append_u32(s_sms_body, pos, SIM_BODY_MAX, mins);
        pos = buf_append_str(s_sms_body, pos, SIM_BODY_MAX, "p");
        pos = buf_append_u32(s_sms_body, pos, SIM_BODY_MAX, secs);
        pos = buf_append_str(s_sms_body, pos, SIM_BODY_MAX,
                             "s. Nhan \"ACK\" hoac goi lai so nay de xac nhan.");
        (void)pos;

        start_sms_transfer(now_ms);
        accepted = 1U;
    }

    return accepted;
}

uint8_t drv_sim_at_request_recovery_sms(uint32_t now_ms)
{
    uint8_t accepted = 0U;

    if (s_sms_state == SMS_SUB_IDLE)
    {
        uint16_t pos = 0U;

        pos = buf_append_str(s_sms_body, pos, SIM_BODY_MAX,
                             "[AN TOAN] Nguoi nha da tu dung day va di lai binh thuong. He thong da tat bao dong.");
        (void)pos;

        start_sms_transfer(now_ms);
        accepted = 1U;
    }

    return accepted;
}

void drv_sim_at_cancel_sms(void)
{
    if (s_sms_state != SMS_SUB_IDLE)
    {
        if ((s_sms_state == SMS_SUB_CMD_CMGS) || (s_sms_state == SMS_SUB_SEND_BODY))
        {
            uart_tx_enqueue_byte(0x1BU); /* ESC */
        }
        sim_rst_pin_write(0U);
        s_sms_state = SMS_SUB_IDLE;
        s_sms_status = SMS_STATUS_IDLE;
    }
}

sms_status_t drv_sim_at_get_sms_status(void)
{
    return s_sms_status;
}

void drv_sim_at_clear_sms_done(void)
{
    if ((s_sms_status == SMS_STATUS_DONE_OK) || (s_sms_status == SMS_STATUS_DONE_FAIL))
    {
        s_sms_status = SMS_STATUS_IDLE;
    }
}

uint8_t drv_sim_at_is_sim_ok(void)
{
    return s_sim_ok;
}

uint8_t drv_sim_at_take_remote_ack(void)
{
    uint8_t val = s_remote_ack;
    s_remote_ack = 0U;
    return val;
}
