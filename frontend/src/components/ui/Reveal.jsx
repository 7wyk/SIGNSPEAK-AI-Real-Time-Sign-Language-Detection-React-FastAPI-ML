import { motion, useReducedMotion } from 'framer-motion';

const EASE = [0.22, 1, 0.36, 1];

/**
 * Fades content in as it scrolls into view, with a small upward movement.
 * Honours the user's reduced-motion preference by rendering statically.
 */
export const Reveal = ({ children, delay = 0, y = 24, className = '', as = 'div' }) => {
    const reduceMotion = useReducedMotion();
    const Component = motion[as] || motion.div;

    if (reduceMotion) {
        const Static = as;
        return <Static className={className}>{children}</Static>;
    }

    return (
        <Component
            className={className}
            initial={{ opacity: 0, y }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true, amount: 0.2 }}
            transition={{ duration: 0.6, delay, ease: EASE }}
        >
            {children}
        </Component>
    );
};

/** Parent that staggers the reveal of its <RevealItem> children. */
export const RevealGroup = ({ children, className = '', stagger = 0.1, delay = 0 }) => {
    const reduceMotion = useReducedMotion();
    if (reduceMotion) return <div className={className}>{children}</div>;

    return (
        <motion.div
            className={className}
            initial="hidden"
            whileInView="visible"
            viewport={{ once: true, amount: 0.2 }}
            variants={{
                hidden: {},
                visible: { transition: { staggerChildren: stagger, delayChildren: delay } },
            }}
        >
            {children}
        </motion.div>
    );
};

export const RevealItem = ({ children, className = '', y = 24 }) => {
    const reduceMotion = useReducedMotion();
    if (reduceMotion) return <div className={className}>{children}</div>;

    return (
        <motion.div
            className={className}
            variants={{
                hidden: { opacity: 0, y },
                visible: { opacity: 1, y: 0, transition: { duration: 0.55, ease: EASE } },
            }}
        >
            {children}
        </motion.div>
    );
};

export default Reveal;
