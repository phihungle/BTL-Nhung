#include "ring_buffer.h"
#include <stddef.h>

void ring_buf_init(ring_buf_t *rb)
{
    if (rb != NULL)
    {
        rb->head = 0U;
        rb->tail = 0U;
    }
}

uint8_t ring_buf_push(ring_buf_t *rb, uint8_t byte)
{
    uint8_t ok = 0U;

    if (rb != NULL)
    {
        uint16_t next_head = (uint16_t)((rb->head + 1U) & RING_BUF_MASK);
        if (next_head != rb->tail)
        {
            rb->data[rb->head] = byte;
            rb->head = next_head;
            ok = 1U;
        }
    }

    return ok;
}

uint8_t ring_buf_pop(ring_buf_t *rb, uint8_t *byte_out)
{
    uint8_t ok = 0U;

    if ((rb != NULL) && (byte_out != NULL))
    {
        if (rb->head != rb->tail)
        {
            *byte_out = rb->data[rb->tail];
            rb->tail = (uint16_t)((rb->tail + 1U) & RING_BUF_MASK);
            ok = 1U;
        }
    }

    return ok;
}

uint8_t ring_buf_is_empty(const ring_buf_t *rb)
{
    uint8_t empty = 1U;

    if (rb != NULL)
    {
        empty = (rb->head == rb->tail) ? 1U : 0U;
    }

    return empty;
}
