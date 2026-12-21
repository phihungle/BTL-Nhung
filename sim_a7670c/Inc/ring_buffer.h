#ifndef RING_BUFFER_H
#define RING_BUFFER_H

#include <stdint.h>

#define RING_BUF_SIZE (256U)
#define RING_BUF_MASK (RING_BUF_SIZE - 1U)

typedef struct
{
    uint8_t data[RING_BUF_SIZE];
    volatile uint16_t head;
    volatile uint16_t tail;
} ring_buf_t;

void ring_buf_init(ring_buf_t *rb);
uint8_t ring_buf_push(ring_buf_t *rb, uint8_t byte);
uint8_t ring_buf_pop(ring_buf_t *rb, uint8_t *byte_out);
uint8_t ring_buf_is_empty(const ring_buf_t *rb);

#endif /* RING_BUFFER_H */
